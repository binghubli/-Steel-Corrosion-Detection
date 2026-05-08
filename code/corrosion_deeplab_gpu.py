import argparse
import json
import math
import os
import random
import shutil
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dataset(dataset: str | Path) -> Path:
    dataset = Path(dataset)
    if dataset.is_file() and dataset.suffix.lower() == ".zip":
        out_dir = dataset.with_suffix("")
        if not out_dir.exists():
            print(f"Extracting dataset to: {out_dir}")
            with zipfile.ZipFile(dataset, "r") as zf:
                zf.extractall(out_dir.parent)
        dataset = out_dir
    required = ["images", "masks", "depths"]
    missing = [name for name in required if not (dataset / name).exists()]
    if missing:
        raise FileNotFoundError(f"Dataset missing folders: {missing}. Root: {dataset}")
    return dataset


def resolve_path(root: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def decode_uncompressed_rle(rle: dict) -> np.ndarray:
    height, width = rle["size"]
    counts = rle["counts"]
    if not isinstance(counts, list):
        raise ValueError("Compressed COCO RLE is not supported without pycocotools.")
    flat = np.zeros(height * width, dtype=np.uint8)
    index = 0
    value = 0
    for run in counts:
        end = min(index + int(run), flat.size)
        if value == 1:
            flat[index:end] = 1
        index = end
        value = 1 - value
    return flat.reshape((width, height)).T


def load_coco_mask(annotation_path: Path, height: int, width: int, image_name: str | None = None) -> np.ndarray:
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_ids: set[int] | None = None
    if image_name:
        image_ids = {
            int(image["id"])
            for image in data.get("images", [])
            if Path(image.get("file_name", "")).name == Path(image_name).name
        }
        if not image_ids and len(data.get("images", [])) == 1:
            image_ids = {int(data["images"][0]["id"])}
    elif len(data.get("images", [])) == 1:
        image_ids = {int(data["images"][0]["id"])}

    mask = np.zeros((height, width), dtype=np.uint8)
    for ann in data.get("annotations", []):
        if image_ids is not None and int(ann.get("image_id", -1)) not in image_ids:
            continue
        segmentation = ann.get("segmentation")
        if isinstance(segmentation, dict):
            ann_mask = decode_uncompressed_rle(segmentation)
        elif isinstance(segmentation, list):
            poly = Image.new("L", (width, height), 0)
            draw = ImageDraw.Draw(poly)
            for points in segmentation:
                if len(points) >= 6:
                    xy = [(float(points[i]), float(points[i + 1])) for i in range(0, len(points), 2)]
                    draw.polygon(xy, outline=1, fill=1)
            ann_mask = np.asarray(poly, dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported segmentation type: {type(segmentation).__name__}")
        ann_h, ann_w = ann_mask.shape[:2]
        crop_h = min(height, ann_h)
        crop_w = min(width, ann_w)
        mask[:crop_h, :crop_w] |= ann_mask[:crop_h, :crop_w]
    return mask


def positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    vals = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if vals[-1] != last:
        vals.append(last)
    return vals


def choose_split(cx: float, width: int) -> str:
    # Spatial splits reduce leakage from overlapping neighboring patches.
    if cx >= width * 0.84:
        return "test"
    if cx >= width * 0.68:
        return "val"
    return "train"


def save_image_array(path: Path, array: np.ndarray) -> None:
    Image.fromarray(array).save(path)


def resolve_prepare_image(root: Path, annotation_path: Path, reference_dataset: str, image_arg: str | None) -> Path:
    explicit = resolve_path(root, image_arg)
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Image file not found: {explicit}")
        return explicit

    reference_image = root / reference_dataset / "full_image.png"
    if reference_image.exists():
        return reference_image

    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    if data.get("images"):
        file_name = data["images"][0].get("file_name", "")
        for base in (root, root.parent):
            matches = list(base.rglob(file_name))
            if matches:
                return matches[0]
    raise FileNotFoundError("Could not resolve source image. Pass --image explicitly.")


def resolve_prepare_depth(root: Path, reference_dataset: str, depth_arg: str | None) -> Path:
    explicit = resolve_path(root, depth_arg)
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Depth file not found: {explicit}")
        return explicit

    for candidate in (root / "depth_map_filled.npy", root / reference_dataset / "full_depth.npy"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not resolve depth map. Pass --depth explicitly.")


def prepare_dataset(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    annotation_path = resolve_path(root, args.annotations)
    if annotation_path is None or not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    image_path = resolve_prepare_image(root, annotation_path, args.reference_dataset, args.image)
    depth_path = resolve_prepare_depth(root, args.reference_dataset, args.depth)
    out_root = resolve_path(root, args.output)
    if out_root is None:
        raise ValueError("--output is required")
    if out_root.exists() and args.overwrite:
        root_resolved = root.resolve()
        out_resolved = out_root.resolve()
        if out_resolved == root_resolved or root_resolved not in out_resolved.parents:
            raise RuntimeError(f"Refusing to overwrite unsafe output path: {out_root}")
        shutil.rmtree(out_root)
    if out_root.exists() and any(out_root.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output already exists and is not empty: {out_root}. Use --overwrite.")

    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image)
    depth = np.load(depth_path).astype(np.float32)
    height = min(image_np.shape[0], depth.shape[0])
    width = min(image_np.shape[1], depth.shape[1])
    image_np = image_np[:height, :width]
    depth = depth[:height, :width]
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    if args.clip_depth_min is not None:
        depth = depth.clip(min=float(args.clip_depth_min))
    mask = load_coco_mask(annotation_path, height, width, image_path.name)

    for sub in ["images", "masks", "depths", "meta"]:
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    save_image_array(out_root / "full_image.png", image_np)
    save_image_array(out_root / "full_mask.png", mask * 255)
    np.save(out_root / "full_depth.npy", depth)

    split_to_ids = {"train": [], "val": [], "test": [], "train_all": []}
    records = []
    patch_id = 0
    xs = positions(width, args.patch_size, args.stride)
    ys = positions(height, args.patch_size, args.stride)
    for y in ys:
        for x in xs:
            y1 = min(y + args.patch_size, height)
            x1 = min(x + args.patch_size, width)
            image_patch = image_np[y:y1, x:x1]
            mask_patch = mask[y:y1, x:x1]
            depth_patch = depth[y:y1, x:x1]

            if image_patch.shape[0] != args.patch_size or image_patch.shape[1] != args.patch_size:
                padded_img = np.zeros((args.patch_size, args.patch_size, 3), dtype=np.uint8)
                padded_mask = np.zeros((args.patch_size, args.patch_size), dtype=np.uint8)
                padded_depth = np.zeros((args.patch_size, args.patch_size), dtype=np.float32)
                padded_img[: image_patch.shape[0], : image_patch.shape[1]] = image_patch
                padded_mask[: mask_patch.shape[0], : mask_patch.shape[1]] = mask_patch
                padded_depth[: depth_patch.shape[0], : depth_patch.shape[1]] = depth_patch
                image_patch, mask_patch, depth_patch = padded_img, padded_mask, padded_depth

            positive_ratio = float(mask_patch.mean())
            keep_negative = ((x // args.stride) + 3 * (y // args.stride)) % 3 == 0
            if positive_ratio < args.min_positive_ratio and not keep_negative:
                continue

            split = choose_split(x + args.patch_size / 2, width)
            stem = f"patch_{patch_id:05d}"
            save_image_array(out_root / "images" / f"{stem}.png", image_patch)
            save_image_array(out_root / "masks" / f"{stem}.png", mask_patch * 255)
            np.save(out_root / "depths" / f"{stem}.npy", depth_patch)
            record = {
                "id": patch_id,
                "file": stem,
                "x": int(x),
                "y": int(y),
                "width": int(args.patch_size),
                "height": int(args.patch_size),
                "positive_ratio": positive_ratio,
                "split": split,
            }
            (out_root / "meta" / f"{stem}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            records.append(record)
            split_to_ids[split].append(patch_id)
            split_to_ids["train_all"].append(patch_id)
            patch_id += 1

    stats = {
        "image_size": [int(height), int(width)],
        "patch_size": int(args.patch_size),
        "stride": int(args.stride),
        "mask_positive_ratio_full": float(mask.mean()),
        "patch_count": len(records),
        "split_counts": {k: len(v) for k, v in split_to_ids.items()},
        "source_image": str(image_path),
        "source_depth": str(depth_path),
        "source_annotations": str(annotation_path),
    }
    (out_root / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "splits.json").write_text(json.dumps(split_to_ids, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def pil_to_normalized_tensor(image: Image.Image, size: int) -> torch.Tensor:
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def resize_mask(mask: Image.Image, size: int) -> torch.Tensor:
    mask = mask.resize((size, size), Image.Resampling.NEAREST)
    arr = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.int64)
    return torch.from_numpy(arr)


def resize_depth(depth: np.ndarray, size: int) -> torch.Tensor:
    depth_image = Image.fromarray(depth.astype(np.float32), mode="F")
    depth_image = depth_image.resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(depth_image, dtype=np.float32).copy())


class CorrosionDataset(Dataset):
    def __init__(self, root: str | Path, image_size: int = 128, augment: bool = False, split: str | None = None):
        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.samples = self._load_samples(split)
        if not self.samples:
            raise FileNotFoundError(f"No patch_*.png files found under {self.root / 'images'}")

    def _load_samples(self, split: str | None) -> list[dict]:
        records_path = self.root / "records.json"
        splits_path = self.root / "splits.json"
        if records_path.exists():
            records = json.loads(records_path.read_text(encoding="utf-8"))
            if split and splits_path.exists():
                splits = json.loads(splits_path.read_text(encoding="utf-8"))
                if split not in splits:
                    raise KeyError(f"Split '{split}' not found in {splits_path}")
                ids = set(int(i) for i in splits[split])
                records = [record for record in records if int(record["id"]) in ids]
            return records

        samples = []
        for image_path in sorted((self.root / "images").glob("patch_*.png")):
            patch_id = int(image_path.stem.split("_")[-1])
            samples.append({"id": patch_id, "file": image_path.stem})
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _first_existing(self, candidates: list[Path], kind: str) -> Path:
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(f"Missing {kind}. Tried: {[str(p) for p in candidates]}")

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        stem = sample.get("file", f"patch_{int(sample['id']):05d}")
        patch_id = int(sample.get("id", stem.split("_")[-1]))
        image_path = self.root / "images" / f"{stem}.png"
        mask_path = self._first_existing(
            [
                self.root / "masks" / f"{stem}.png",
                self.root / "masks" / f"mask_{patch_id:05d}.png",
                self.root / "masks" / f"mask_{patch_id:04d}.png",
                self.root / "masks" / f"patch_{patch_id:05d}.png",
                self.root / "masks" / f"patch_{patch_id:04d}.png",
            ],
            "mask",
        )
        depth_path = self._first_existing(
            [
                self.root / "depths" / f"{stem}.npy",
                self.root / "depths" / f"depth_{patch_id:05d}.npy",
                self.root / "depths" / f"depth_{patch_id:04d}.npy",
                self.root / "depths" / f"patch_{patch_id:05d}.npy",
                self.root / "depths" / f"patch_{patch_id:04d}.npy",
            ],
            "depth",
        )

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        depth = np.load(depth_path).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                depth = np.fliplr(depth).copy()
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                depth = np.flipud(depth).copy()
            if random.random() < 0.35:
                angle = random.uniform(-12.0, 12.0)
                image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
                mask = mask.rotate(angle, resample=Image.Resampling.NEAREST)
                depth_img = Image.fromarray(depth, mode="F")
                depth = np.asarray(depth_img.rotate(angle, resample=Image.Resampling.BILINEAR), dtype=np.float32)
            if random.random() < 0.35:
                arr = np.asarray(image, dtype=np.float32)
                brightness = random.uniform(0.9, 1.1)
                contrast = random.uniform(0.9, 1.1)
                arr = (arr - 127.5) * contrast + 127.5
                arr = np.clip(arr * brightness, 0, 255).astype(np.uint8)
                image = Image.fromarray(arr, mode="RGB")

        image_tensor = pil_to_normalized_tensor(image, self.image_size)
        mask_tensor = resize_mask(mask, self.image_size)
        depth_tensor = resize_depth(depth, self.image_size).clamp_min(0.0)
        return image_tensor, mask_tensor, depth_tensor, patch_id


class DeepLabCorrosionDepth(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None
        backbone_weights = ResNet50_Weights.DEFAULT if pretrained and weights is None else None
        self.deeplab = deeplabv3_resnet50(weights=weights, weights_backbone=backbone_weights)
        self.deeplab.classifier[4] = nn.Conv2d(256, 2, kernel_size=1)
        self.depth_head = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.15),
            nn.Conv2d(256, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        size = x.shape[-2:]
        features = self.deeplab.backbone(x)
        seg_logits = self.deeplab.classifier(features["out"])
        depth = self.depth_head(features["out"])
        seg_logits = F.interpolate(seg_logits, size=size, mode="bilinear", align_corners=False)
        depth = F.interpolate(depth, size=size, mode="bilinear", align_corners=False)
        return {"seg": seg_logits, "depth": F.softplus(depth).squeeze(1)}


def init_from_single_seg_checkpoint(model: DeepLabCorrosionDepth, checkpoint_path: str | Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    target_state = model.state_dict()
    updates = {}
    copied = 0
    converted = 0
    skipped = 0

    for source_key, value in source_state.items():
        target_key = "deeplab." + source_key[len("model.") :] if source_key.startswith("model.") else source_key
        if target_key not in target_state:
            skipped += 1
            continue
        if target_state[target_key].shape == value.shape:
            updates[target_key] = value
            copied += 1
            continue

        # The single-head model stores a sigmoid logit z. Two-class softmax with
        # logits [0, z] gives the same foreground probability, so this preserves
        # the learned segmentation decision boundary.
        if target_key == "deeplab.classifier.4.weight" and value.shape[0] == 1 and target_state[target_key].shape[0] == 2:
            new_value = target_state[target_key].clone()
            new_value[0].zero_()
            new_value[1].copy_(value[0])
            updates[target_key] = new_value
            converted += 1
            continue
        if target_key == "deeplab.classifier.4.bias" and value.shape[0] == 1 and target_state[target_key].shape[0] == 2:
            new_value = target_state[target_key].clone()
            new_value[0].zero_()
            new_value[1].copy_(value[0])
            updates[target_key] = new_value
            converted += 1
            continue
        skipped += 1

    target_state.update(updates)
    model.load_state_dict(target_state)
    return {"checkpoint": str(checkpoint_path), "copied": copied, "converted": converted, "skipped": skipped}


def init_from_depth_checkpoint(model: DeepLabCorrosionDepth, checkpoint_path: str | Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source_state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(source_state, strict=False)
    real_unexpected = [key for key in unexpected if not key.startswith("deeplab.aux_classifier.")]
    if real_unexpected:
        raise RuntimeError(f"Depth checkpoint has unexpected keys: {real_unexpected}")
    return {"checkpoint": str(checkpoint_path), "missing": missing, "unexpected_ignored": len(unexpected) - len(real_unexpected)}


class DiceLoss(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)[:, 1]
        target = target.float()
        inter = (probs * target).sum(dim=(1, 2))
        denom = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        return (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()


def compute_metrics(seg_logits: torch.Tensor, depth_pred: torch.Tensor, mask: torch.Tensor, depth: torch.Tensor) -> dict:
    pred = torch.argmax(seg_logits, dim=1)
    pred_f = pred.float()
    mask_f = mask.float()
    inter = (pred_f * mask_f).sum()
    union = pred_f.sum() + mask_f.sum() - inter
    dice_denom = pred_f.sum() + mask_f.sum()
    metrics = {
        "iou": (inter / (union + 1e-6)).item(),
        "dice": ((2 * inter) / (dice_denom + 1e-6)).item(),
    }
    corrosion_pixels = mask > 0
    if corrosion_pixels.any():
        metrics["depth_mae"] = torch.abs(depth_pred[corrosion_pixels] - depth[corrosion_pixels]).mean().item()
    else:
        metrics["depth_mae"] = 0.0
    return metrics


def split_indices(n: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    val_n = max(1, int(n * val_ratio))
    return indices[val_n:], indices[:val_n]


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    dataset_root = resolve_dataset(args.dataset)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Install a CUDA PyTorch build or use --device cpu --allow-cpu.")

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("Refusing to train on CPU. Use --allow-cpu only when you really want CPU training.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    has_named_splits = (dataset_root / "records.json").exists() and (dataset_root / "splits.json").exists()
    if has_named_splits:
        train_ds = CorrosionDataset(dataset_root, image_size=args.image_size, augment=True, split=args.train_split)
        val_ds = CorrosionDataset(dataset_root, image_size=args.image_size, augment=False, split=args.val_split)
    else:
        train_base = CorrosionDataset(dataset_root, image_size=args.image_size, augment=True)
        val_base = CorrosionDataset(dataset_root, image_size=args.image_size, augment=False)
        train_idx, val_idx = split_indices(len(train_base), args.val_ratio, args.seed)
        train_ds = Subset(train_base, train_idx)
        val_ds = Subset(val_base, val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = DeepLabCorrosionDepth(pretrained=not args.no_pretrained).to(device)
    init_info = None
    if args.init_single_seg_checkpoint:
        init_info = init_from_single_seg_checkpoint(model, args.init_single_seg_checkpoint)
        print(f"Initialized from single segmentation checkpoint: {init_info}")
    elif args.init_depth_checkpoint:
        init_info = init_from_depth_checkpoint(model, args.init_depth_checkpoint)
        print(f"Initialized from depth checkpoint: {init_info}")
    ce_weight = torch.tensor([1.0, args.corrosion_weight], device=device)
    ce_loss = nn.CrossEntropyLoss(weight=ce_weight)
    dice_loss = DiceLoss()
    depth_loss_fn = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp)
    grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", 1)))

    best_score = -math.inf
    history = []
    print(f"Dataset: {dataset_root}")
    print(f"Samples: train={len(train_ds)}, val={len(val_ds)}")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, (image, mask, depth, _) in enumerate(train_loader, start=1):
            image = image.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            depth = depth.to(device, non_blocking=True)
            corrosion = mask > 0

            with torch.amp.autocast("cuda", enabled=device.type == "cuda" and args.amp):
                out = model(image)
                seg_loss = ce_loss(out["seg"], mask) + args.dice_weight * dice_loss(out["seg"], mask)
                if corrosion.any():
                    dep_loss = depth_loss_fn(out["depth"][corrosion], depth[corrosion])
                else:
                    dep_loss = out["depth"].sum() * 0.0
                raw_loss = seg_loss + args.depth_weight * dep_loss
                loss = raw_loss / grad_accum_steps
            scaler.scale(loss).backward()
            if step % grad_accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_loss += raw_loss.item()

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, args.amp)
        train_loss /= max(1, len(train_loader))
        score = val_metrics["dice"] - 0.03 * val_metrics["depth_mae"]
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics, "lr": scheduler.get_last_lr()[0]}
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"loss={train_loss:.4f} val_iou={val_metrics['iou']:.4f} "
            f"val_dice={val_metrics['dice']:.4f} depth_mae={val_metrics['depth_mae']:.4f}mm"
        )

        clean_args = {k: v for k, v in vars(args).items() if k != "func"}
        checkpoint = {
            "model": model.state_dict(),
            "args": clean_args,
            "epoch": epoch,
            "metrics": val_metrics,
            "dataset_root": str(dataset_root),
            "init_info": init_info,
        }
        torch.save(checkpoint, out_dir / "last_model.pth")
        if score > best_score:
            best_score = score
            torch.save(checkpoint, out_dir / "best_model.pth")
            print(f"  saved best_model.pth (score={best_score:.4f})")

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"Training finished. Best checkpoint: {out_dir / 'best_model.pth'}")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> dict:
    model.eval()
    total = {"iou": 0.0, "dice": 0.0, "depth_mae": 0.0}
    for image, mask, depth, _ in loader:
        image = image.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda" and amp):
            out = model(image)
        metrics = compute_metrics(out["seg"], out["depth"], mask, depth)
        for key in total:
            total[key] += metrics[key]
    return {key: value / max(1, len(loader)) for key, value in total.items()}


def connected_components(mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    visited = np.zeros(mask.shape, dtype=bool)
    components = []
    h, w = mask.shape
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            points = []
            q = deque([(y, x)])
            visited[y, x] = True
            while q:
                cy, cx = q.popleft()
                points.append((cy, cx))
                for ny in (cy - 1, cy, cy + 1):
                    for nx in (cx - 1, cx, cx + 1):
                        if ny == cy and nx == cx:
                            continue
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if len(points) >= min_area:
                components.append(np.asarray(points, dtype=np.int32))
    return components


def draw_prediction(image: Image.Image, pred_mask: np.ndarray, depth: np.ndarray, min_area: int) -> Image.Image:
    image = image.convert("RGB")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask_img = Image.fromarray((pred_mask.astype(np.uint8) * 110), mode="L").resize(image.size, Image.Resampling.NEAREST)
    red = Image.new("RGBA", image.size, (255, 45, 30, 0))
    red.putalpha(mask_img)
    overlay.alpha_composite(red)
    annotated = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    sx = image.size[0] / pred_mask.shape[1]
    sy = image.size[1] / pred_mask.shape[0]
    for i, comp in enumerate(connected_components(pred_mask, min_area), start=1):
        ys = comp[:, 0]
        xs = comp[:, 1]
        mean_depth = float(depth[ys, xs].mean()) if len(comp) else 0.0
        x0, x1 = int(xs.min() * sx), int((xs.max() + 1) * sx)
        y0, y1 = int(ys.min() * sy), int((ys.max() + 1) * sy)
        draw.rectangle([x0, y0, x1, y1], outline=(255, 230, 0), width=2)
        label = f"#{i} avg {mean_depth:.3f} mm"
        text_box = draw.textbbox((x0, y0), label, font=font)
        draw.rectangle([text_box[0], text_box[1], text_box[2] + 4, text_box[3] + 4], fill=(0, 0, 0))
        draw.text((x0 + 2, y0 + 2), label, fill=(255, 255, 255), font=font)
    return annotated


@torch.no_grad()
def predict_tiled(
    model: nn.Module,
    image: Image.Image,
    device: torch.device,
    tile: int,
    stride: int,
    amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    image = image.convert("RGB")
    width, height = image.size
    prob_sum = np.zeros((height, width), dtype=np.float32)
    depth_sum = np.zeros((height, width), dtype=np.float32)
    count = np.zeros((height, width), dtype=np.float32)
    image_np = np.asarray(image)

    for y in positions(height, tile, stride):
        for x in positions(width, tile, stride):
            crop_np = image_np[y : min(y + tile, height), x : min(x + tile, width)]
            h, w = crop_np.shape[:2]
            padded = Image.new("RGB", (tile, tile), (0, 0, 0))
            padded.paste(Image.fromarray(crop_np), (0, 0))
            tensor = pil_to_normalized_tensor(padded, tile).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda" and amp):
                out = model(tensor)
            prob = torch.softmax(out["seg"], dim=1)[0, 1].float().cpu().numpy()
            depth = out["depth"][0].float().cpu().numpy()
            prob_sum[y : y + h, x : x + w] += prob[:h, :w]
            depth_sum[y : y + h, x : x + w] += depth[:h, :w]
            count[y : y + h, x : x + w] += 1.0

    count[count == 0] = 1.0
    return prob_sum / count, depth_sum / count


@torch.no_grad()
def predict(args: argparse.Namespace) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    train_args = checkpoint.get("args", {})
    image_size = args.image_size or int(train_args.get("image_size", 128))
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("Refusing to infer on CPU. Use --allow-cpu only when you really want CPU inference.")

    model = DeepLabCorrosionDepth(pretrained=False).to(device)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    ignored = [key for key in unexpected if key.startswith("deeplab.aux_classifier.")]
    real_unexpected = [key for key in unexpected if not key.startswith("deeplab.aux_classifier.")]
    if missing or real_unexpected:
        raise RuntimeError(f"Checkpoint does not match model. missing={missing}, unexpected={real_unexpected}")
    if ignored:
        print(f"Ignored unused auxiliary classifier weights: {len(ignored)} tensors")
    model.eval()

    image_paths = []
    source = Path(args.input)
    if source.is_dir():
        image_paths = sorted(source.glob("*.png")) + sorted(source.glob("*.jpg")) + sorted(source.glob("*.jpeg"))
    else:
        image_paths = [source]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        if args.max_side and max(image.size) > args.max_side:
            image.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
        if args.tile_size > 0:
            stride = args.stride or max(1, args.tile_size // 2)
            prob, depth = predict_tiled(model, image, device, args.tile_size, stride, args.amp)
        else:
            tensor = pil_to_normalized_tensor(image, image_size).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda" and args.amp):
                out = model(tensor)
            prob = torch.softmax(out["seg"], dim=1)[0, 1].float().cpu().numpy()
            depth = out["depth"][0].float().cpu().numpy()
        pred_mask = prob >= args.threshold
        annotated = draw_prediction(image, pred_mask, depth, args.min_area)
        annotated.save(out_dir / f"{image_path.stem}_annotated.png")
        np.save(out_dir / f"{image_path.stem}_pred_depth.npy", depth)
        Image.fromarray((pred_mask.astype(np.uint8) * 255), mode="L").save(out_dir / f"{image_path.stem}_pred_mask.png")
        Image.fromarray((prob * 255).clip(0, 255).astype(np.uint8), mode="L").save(out_dir / f"{image_path.stem}_probability.png")
    print(f"Saved predictions to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepLabV3 corrosion segmentation and mean-depth annotation")
    sub = parser.add_subparsers(dest="command", required=True)

    prep_p = sub.add_parser("prepare")
    prep_p.add_argument("--root", default=".")
    prep_p.add_argument("--annotations", default="annotations/instances_default.json")
    prep_p.add_argument("--image", default=None)
    prep_p.add_argument("--depth", default=None)
    prep_p.add_argument("--reference-dataset", default="Improved_Corrosion_Dataset_256")
    prep_p.add_argument("--output", default="Improved_Corrosion_Dataset_256_revised")
    prep_p.add_argument("--patch-size", type=int, default=256)
    prep_p.add_argument("--stride", type=int, default=96)
    prep_p.add_argument("--min-positive-ratio", type=float, default=0.002)
    prep_p.add_argument("--clip-depth-min", type=float, default=0.0)
    prep_p.add_argument("--overwrite", action="store_true")
    prep_p.set_defaults(func=prepare_dataset)

    train_p = sub.add_parser("train")
    train_p.add_argument("--dataset", default="Improved_Corrosion_Dataset_256_revised")
    train_p.add_argument("--output-dir", default="runs/deeplab_corrosion_revised")
    train_p.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    train_p.add_argument("--allow-cpu", action="store_true")
    train_p.add_argument("--epochs", type=int, default=80)
    train_p.add_argument("--batch-size", type=int, default=6)
    train_p.add_argument("--image-size", type=int, default=256)
    train_p.add_argument("--workers", type=int, default=2)
    train_p.add_argument("--lr", type=float, default=3e-4)
    train_p.add_argument("--weight-decay", type=float, default=1e-4)
    train_p.add_argument("--val-ratio", type=float, default=0.2)
    train_p.add_argument("--train-split", default="train")
    train_p.add_argument("--val-split", default="val")
    train_p.add_argument("--seed", type=int, default=42)
    train_p.add_argument("--corrosion-weight", type=float, default=2.0)
    train_p.add_argument("--dice-weight", type=float, default=0.7)
    train_p.add_argument("--depth-weight", type=float, default=0.35)
    train_p.add_argument("--no-pretrained", action="store_true")
    train_p.add_argument("--init-single-seg-checkpoint", default=None)
    train_p.add_argument("--init-depth-checkpoint", default=None)
    train_p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    train_p.set_defaults(func=train)

    pred_p = sub.add_parser("predict")
    pred_p.add_argument("--checkpoint", default="runs/deeplab_corrosion_revised/best_model.pth")
    pred_p.add_argument("--input", default="web_corrosion_test/original_images")
    pred_p.add_argument("--output-dir", default="web_corrosion_test/results_1")
    pred_p.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    pred_p.add_argument("--allow-cpu", action="store_true")
    pred_p.add_argument("--image-size", type=int, default=None)
    pred_p.add_argument("--threshold", type=float, default=0.5)
    pred_p.add_argument("--min-area", type=int, default=25)
    pred_p.add_argument("--tile-size", type=int, default=256)
    pred_p.add_argument("--stride", type=int, default=128)
    pred_p.add_argument("--max-side", type=int, default=1024)
    pred_p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    pred_p.set_defaults(func=predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
