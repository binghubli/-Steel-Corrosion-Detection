from __future__ import annotations

import io
import json
import math
import os
import hashlib
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from corrosion_deeplab_gpu import DeepLabCorrosionDepth, pil_to_normalized_tensor


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_CACHE_DIR = Path(
    os.getenv(
        "CORROSION_CHECKPOINT_CACHE_DIR",
        str(Path(tempfile.gettempdir()) / "corrosion_checkpoint_cache"),
    )
)
DEFAULT_CHECKPOINT = Path(
    os.getenv(
        "CORROSION_CHECKPOINT",
        str(ROOT / "runs" / "hparam_control" / "batch_4_e40_lr5e-5" / "best_model.pth"),
    )
)


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint_path(checkpoint: str | Path) -> Path:
    checkpoint = Path(checkpoint)
    if checkpoint.exists():
        return checkpoint

    checkpoint_url = os.getenv("CORROSION_CHECKPOINT_URL", "").strip()
    if not checkpoint_url:
        return checkpoint

    CHECKPOINT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CHECKPOINT_CACHE_DIR / checkpoint.name
    expected_sha256 = os.getenv("CORROSION_CHECKPOINT_SHA256", "").strip().lower()
    if cached.exists():
        if expected_sha256:
            if file_sha256(cached).lower() == expected_sha256:
                return cached
            cached.unlink(missing_ok=True)
        else:
            return cached

    tmp = CHECKPOINT_CACHE_DIR / f"{checkpoint.name}.download"
    try:
        urllib.request.urlretrieve(checkpoint_url, tmp)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"权重下载失败：{checkpoint_url}，错误：{exc}") from exc
    downloaded_size = tmp.stat().st_size
    if downloaded_size < 8 * 1024 * 1024:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"权重下载失败：{checkpoint_url}，下载文件异常偏小（{downloaded_size} bytes）。"
        )
    if expected_sha256:
        actual = file_sha256(tmp).lower()
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"权重哈希校验失败：expected={expected_sha256}, actual={actual}"
            )
    tmp.replace(cached)
    return cached


@dataclass(frozen=True)
class InferenceSettings:
    threshold: float = 0.5
    tile_size: int = 256
    stride: int = 128
    max_predict_side: int = 1400
    crop_mode: str = "auto"
    manual_box: tuple[int, int, int, int] | None = None
    min_component_area: int = 80
    amp: bool = True


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for item in candidates:
        path = Path(item)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到 CUDA，无法使用 GPU 推理。请切换为 auto 或 cpu。")
    return torch.device(choice)


def load_model(checkpoint: str | Path, device_choice: str = "auto") -> tuple[DeepLabCorrosionDepth, torch.device]:
    checkpoint = resolve_checkpoint_path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"模型权重不存在：{checkpoint}。请检查路径，或配置 CORROSION_CHECKPOINT_URL 进行在线下载。"
        )
    device = resolve_device(device_choice)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = DeepLabCorrosionDepth(pretrained=False).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    unexpected = [key for key in unexpected if not key.startswith("deeplab.aux_classifier.")]
    if missing or unexpected:
        raise RuntimeError(f"模型权重与结构不匹配：missing={missing[:5]}, unexpected={unexpected[:5]}")
    model.eval()
    return model, device


def load_image(file_obj: Any) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(file_obj)).convert("RGB")


def largest_component(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    best: list[tuple[int, int]] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            pts: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                pts.append((cy, cx))
                for ny in (cy - 1, cy, cy + 1):
                    for nx in (cx - 1, cx, cx + 1):
                        if ny == cy and nx == cx:
                            continue
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            if len(pts) > len(best):
                best = pts
    out = np.zeros_like(mask, dtype=bool)
    if best:
        yy, xx = zip(*best)
        out[np.asarray(yy), np.asarray(xx)] = True
    return out


def locate_plate(image: Image.Image, max_side: int = 900) -> tuple[int, int, int, int]:
    image = ImageOps.exif_transpose(image).convert("RGB")
    w0, h0 = image.size
    scale = min(1.0, max_side / max(w0, h0))
    small = image.resize((int(w0 * scale), int(h0 * scale)), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx, mn = arr.max(axis=2), arr.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    gray = arr.mean(axis=2)
    edge = np.asarray(small.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    red_brown = (r > g * 1.05) & (r > b * 1.05) & (sat > 0.06)
    dark_gray_texture = (gray > 0.12) & (gray < 0.72) & (sat < 0.36) & (edge > np.quantile(edge, 0.56))
    candidates = dark_gray_texture | red_brown

    margin_y = max(1, int(candidates.shape[0] * 0.02))
    margin_x = max(1, int(candidates.shape[1] * 0.02))
    candidates[:margin_y, :] = False
    candidates[-margin_y:, :] = False
    candidates[:, :margin_x] = False
    candidates[:, -margin_x:] = False

    comp = largest_component(candidates)
    if comp.sum() < candidates.size * 0.04:
        comp = largest_component(edge > np.quantile(edge, 0.68))
    ys, xs = np.where(comp)
    if len(xs) == 0:
        return (0, 0, w0, h0)

    x1, x2 = np.percentile(xs, [1, 99])
    y1, y2 = np.percentile(ys, [1, 99])
    pad_x = 0.06 * (x2 - x1)
    pad_y = 0.06 * (y2 - y1)
    x1 = max(0, int((x1 - pad_x) / scale))
    y1 = max(0, int((y1 - pad_y) / scale))
    x2 = min(w0, int((x2 + pad_x) / scale))
    y2 = min(h0, int((y2 + pad_y) / scale))

    if (x2 - x1) * (y2 - y1) < 0.12 * w0 * h0:
        x1 = max(0, x1 - int(0.08 * w0))
        x2 = min(w0, x2 + int(0.08 * w0))
        y1 = max(0, y1 - int(0.08 * h0))
        y2 = min(h0, y2 + int(0.08 * h0))
    return clamp_box((x1, y1, x2, y2), image.size)


def clamp_box(box: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return (x1, y1, x2, y2)


def choose_crop_box(image: Image.Image, settings: InferenceSettings) -> tuple[tuple[int, int, int, int], str]:
    if settings.crop_mode == "none":
        return (0, 0, image.size[0], image.size[1]), "整图检测"
    if settings.crop_mode == "manual" and settings.manual_box is not None:
        return clamp_box(settings.manual_box, image.size), "手动裁剪"
    return locate_plate(image), "自动裁剪"


def positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, stride))
    last = length - tile
    if values[-1] != last:
        values.append(last)
    return values


@torch.no_grad()
def predict_tiled(
    model: DeepLabCorrosionDepth,
    image: Image.Image,
    device: torch.device,
    tile: int,
    stride: int,
    amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    image = image.convert("RGB")
    w, h = image.size
    prob_sum = np.zeros((h, w), dtype=np.float32)
    depth_sum = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    arr = np.asarray(image)
    for y in positions(h, tile, stride):
        for x in positions(w, tile, stride):
            crop = arr[y : min(y + tile, h), x : min(x + tile, w)]
            ch, cw = crop.shape[:2]
            padded = Image.new("RGB", (tile, tile), (0, 0, 0))
            padded.paste(Image.fromarray(crop), (0, 0))
            tensor = pil_to_normalized_tensor(padded, tile).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda" and amp):
                out = model(tensor)
            prob = torch.softmax(out["seg"], dim=1)[0, 1].float().cpu().numpy()
            depth = out["depth"][0].float().cpu().numpy()
            prob_sum[y : y + ch, x : x + cw] += prob[:ch, :cw]
            depth_sum[y : y + ch, x : x + cw] += depth[:ch, :cw]
            count[y : y + ch, x : x + cw] += 1.0
    count[count == 0] = 1.0
    return prob_sum / count, depth_sum / count


def color_ramp(values: np.ndarray, anchors: np.ndarray, valid: np.ndarray | None = None) -> Image.Image:
    values = np.clip(values, 0, 1)
    scaled = values * (len(anchors) - 1)
    idx = np.floor(scaled).astype(np.int32)
    idx = np.clip(idx, 0, len(anchors) - 2)
    frac = scaled - idx
    rgb = anchors[idx] * (1 - frac[..., None]) + anchors[idx + 1] * frac[..., None]
    if valid is not None:
        rgb = rgb.copy()
        rgb[~valid] = np.array([242, 242, 242], dtype=np.float32)
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8), mode="RGB")


def probability_heatmap(prob: np.ndarray) -> Image.Image:
    anchors = np.array(
        [[38, 70, 83], [42, 121, 142], [87, 167, 115], [232, 196, 111], [216, 97, 77]],
        dtype=np.float32,
    )
    return color_ramp(prob, anchors)


def depth_heatmap(depth: np.ndarray, pred: np.ndarray) -> Image.Image:
    anchors = np.array(
        [[110, 166, 205], [134, 193, 126], [238, 202, 116], [216, 97, 77], [128, 45, 70]],
        dtype=np.float32,
    )
    if pred.any():
        high = max(0.2, float(np.percentile(depth[pred], 95)))
        scaled = np.clip(depth / high, 0, 1)
    else:
        scaled = np.zeros_like(depth, dtype=np.float32)
    return color_ramp(scaled, anchors, valid=pred)


def mask_preview(pred: np.ndarray) -> Image.Image:
    out = np.zeros((*pred.shape, 3), dtype=np.uint8)
    out[pred] = np.array([216, 97, 77], dtype=np.uint8)
    out[~pred] = np.array([238, 238, 238], dtype=np.uint8)
    return Image.fromarray(out, mode="RGB")


def connected_components(mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    h, w = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    components: list[np.ndarray] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            pts: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                pts.append((cy, cx))
                for ny in (cy - 1, cy, cy + 1):
                    for nx in (cx - 1, cx, cx + 1):
                        if ny == cy and nx == cx:
                            continue
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            if len(pts) >= min_area:
                components.append(np.asarray(pts, dtype=np.int32))
    return sorted(components, key=lambda comp: len(comp), reverse=True)


def overlay_and_label(image: Image.Image, pred: np.ndarray, depth: np.ndarray, min_area: int) -> tuple[Image.Image, list[dict]]:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    alpha = Image.fromarray((pred.astype(np.uint8) * 118), mode="L")
    red = Image.new("RGBA", image.size, (216, 73, 66, 0))
    red.putalpha(alpha)
    overlay.alpha_composite(red)
    out = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(out)
    label_font = font(max(15, int(max(image.size) * 0.014)), True)
    components_info: list[dict] = []
    sx = image.size[0] / pred.shape[1]
    sy = image.size[1] / pred.shape[0]
    for idx, comp in enumerate(connected_components(pred, min_area), start=1):
        ys, xs = comp[:, 0], comp[:, 1]
        values = depth[ys, xs]
        x1, x2 = int(xs.min() * sx), int((xs.max() + 1) * sx)
        y1, y2 = int(ys.min() * sy), int((ys.max() + 1) * sy)
        mean_depth = float(values.mean())
        max_depth = float(values.max())
        area_ratio = float(len(comp) / pred.size)
        components_info.append(
            {
                "编号": idx,
                "面积占比": round(area_ratio, 6),
                "平均深度/mm": round(mean_depth, 4),
                "最大深度/mm": round(max_depth, 4),
                "外接框": [x1, y1, x2, y2],
            }
        )
        draw.rectangle((x1, y1, x2, y2), outline=(255, 210, 69), width=max(2, int(max(image.size) * 0.003)))
        text = f"#{idx} avg {mean_depth:.2f} mm"
        tb = draw.textbbox((x1, y1), text, font=label_font)
        draw.rectangle((tb[0], tb[1], tb[2] + 8, tb[3] + 6), fill=(0, 0, 0))
        draw.text((x1 + 4, y1 + 3), text, font=label_font, fill=(255, 255, 255))
    return out, components_info


def severity_level(area_ratio: float, mean_depth: float) -> tuple[str, str]:
    area_level = 0 if area_ratio < 0.05 else 1 if area_ratio <= 0.15 else 2
    depth_level = 0 if mean_depth < 0.30 else 1 if mean_depth <= 0.60 else 2
    level = max(area_level, depth_level)
    names = ["轻微", "中等", "较严重"]
    basis = f"面积等级：{names[area_level]}；深度等级：{names[depth_level]}"
    return names[level], basis


def analysis_text(area_ratio: float, mean_depth: float, max_depth: float, component_count: int, severity: str) -> str:
    if area_ratio <= 0:
        return "当前阈值下未检测到明显腐蚀区域。可降低阈值复查，或确认输入图像是否包含钢板主体。"
    return (
        f"模型在裁剪区域内检测到 {component_count} 个连通腐蚀斑块，预测腐蚀面积占比为 {area_ratio:.3f}，"
        f"预测平均深度为 {mean_depth:.3f} mm，最大深度为 {max_depth:.3f} mm。"
        f"按面积与平均深度的辅助规则，当前腐蚀程度判定为“{severity}”。"
        "该结论为模型辅助分析结果，不作为正式工程定级标准。"
    )


def analyze_image(
    model: DeepLabCorrosionDepth,
    device: torch.device,
    image: Image.Image,
    settings: InferenceSettings,
) -> dict:
    original = ImageOps.exif_transpose(image).convert("RGB")
    box, crop_label = choose_crop_box(original, settings)
    crop = original.crop(box)
    predict_crop = crop.copy()
    predict_crop.thumbnail((settings.max_predict_side, settings.max_predict_side), Image.Resampling.LANCZOS)
    prob, depth = predict_tiled(
        model,
        predict_crop,
        device,
        settings.tile_size,
        settings.stride,
        settings.amp,
    )
    pred = prob >= settings.threshold
    annotated, components = overlay_and_label(predict_crop, pred, depth, settings.min_component_area)
    prob_img = probability_heatmap(prob)
    mask_img = mask_preview(pred)
    depth_img = depth_heatmap(depth, pred)
    if pred.any():
        mean_depth = float(depth[pred].mean())
        max_depth = float(depth[pred].max())
    else:
        mean_depth = 0.0
        max_depth = 0.0
    area_ratio = float(pred.mean())
    severity, severity_basis = severity_level(area_ratio, mean_depth)
    summary = {
        "crop_mode": crop_label,
        "crop_box": box,
        "threshold": settings.threshold,
        "tile_size": settings.tile_size,
        "stride": settings.stride,
        "input_size": original.size,
        "inference_size": predict_crop.size,
        "pred_area_ratio": round(area_ratio, 6),
        "mean_pred_depth_mm": round(mean_depth, 6),
        "max_pred_depth_mm": round(max_depth, 6),
        "component_count": len(components),
        "severity": severity,
        "severity_basis": severity_basis,
        "analysis": analysis_text(area_ratio, mean_depth, max_depth, len(components), severity),
        "components": components,
    }
    return {
        "summary": summary,
        "original": original,
        "crop": predict_crop,
        "annotated": annotated,
        "probability": prob_img,
        "mask": mask_img,
        "depth": depth_img,
    }


def image_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def json_bytes(data: dict) -> bytes:
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


def result_to_row(filename: str, result: dict) -> dict:
    summary = result["summary"]
    return {
        "文件名": filename,
        "裁剪方式": summary["crop_mode"],
        "腐蚀面积占比": summary["pred_area_ratio"],
        "平均深度/mm": summary["mean_pred_depth_mm"],
        "最大深度/mm": summary["max_pred_depth_mm"],
        "斑块数量": summary["component_count"],
        "辅助等级": summary["severity"],
        "阈值": summary["threshold"],
    }


def rows_to_csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    output = io.StringIO()
    headers = list(rows[0].keys())
    output.write(",".join(headers) + "\n")
    for row in rows:
        values = [str(row.get(header, "")).replace(",", "，") for header in headers]
        output.write(",".join(values) + "\n")
    return output.getvalue().encode("utf-8-sig")
