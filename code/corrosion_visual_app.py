from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from app_inference_utils import (
    DEFAULT_CHECKPOINT,
    InferenceSettings,
    analyze_image,
    image_bytes,
    json_bytes,
    load_image,
    load_model,
    result_to_row,
    rows_to_csv_bytes,
)


SINGLE_RESULT_KEY = "single_detection_result"
BATCH_RESULT_KEY = "batch_detection_result"


st.set_page_config(
    page_title="钢板腐蚀检测与深度分析",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="正在加载模型权重...")
def cached_model(checkpoint: str, device_choice: str):
    return load_model(checkpoint, device_choice)


def css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.35rem; padding-bottom: 2rem; max-width: 1480px; }
        h1, h2, h3 { letter-spacing: 0; }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e7e7e7;
            padding: 14px 16px;
            border-radius: 6px;
        }
        .notice {
            border-left: 4px solid #4C78A8;
            background: #f7f9fb;
            padding: 12px 14px;
            color: #333;
            border-radius: 4px;
            margin: 0.25rem 0 1rem 0;
        }
        .small-note { color: #666; font-size: 0.92rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hydrate_env_from_secrets() -> None:
    for key in (
        "CORROSION_CHECKPOINT",
        "CORROSION_CHECKPOINT_URL",
        "CORROSION_CHECKPOINT_SHA256",
        "CORROSION_CHECKPOINT_CACHE_DIR",
    ):
        if key not in os.environ and key in st.secrets:
            os.environ[key] = str(st.secrets[key])


def sidebar_settings() -> tuple[str, str, InferenceSettings]:
    st.sidebar.header("模型与参数")
    checkpoint = st.sidebar.text_input("模型权重路径", value=str(DEFAULT_CHECKPOINT))
    st.sidebar.caption("若云端没有本地权重文件，可在 Secrets 中配置 `CORROSION_CHECKPOINT_URL` 自动下载。")
    device_choice = st.sidebar.selectbox("推理设备", ["auto", "cuda", "cpu"], index=0)
    threshold = st.sidebar.slider("腐蚀判定阈值", 0.10, 0.90, 0.50, 0.01)
    crop_label = st.sidebar.selectbox("裁剪模式", ["自动裁剪钢板区域", "手动输入裁剪框", "整图检测"], index=0)
    crop_mode = {"自动裁剪钢板区域": "auto", "手动输入裁剪框": "manual", "整图检测": "none"}[crop_label]
    manual_box = None
    if crop_mode == "manual":
        st.sidebar.caption("裁剪框坐标以原始图像左上角为原点。")
        x1 = st.sidebar.number_input("x1", min_value=0, value=0, step=10)
        y1 = st.sidebar.number_input("y1", min_value=0, value=0, step=10)
        x2 = st.sidebar.number_input("x2", min_value=1, value=1400, step=10)
        y2 = st.sidebar.number_input("y2", min_value=1, value=1000, step=10)
        manual_box = (int(x1), int(y1), int(x2), int(y2))

    with st.sidebar.expander("高级参数", expanded=False):
        tile_size = st.number_input("Tile size", min_value=128, max_value=768, value=256, step=64)
        stride = st.number_input("Stride", min_value=64, max_value=512, value=128, step=32)
        max_predict_side = st.number_input("最大推理边长", min_value=512, max_value=2400, value=1400, step=100)
        min_component_area = st.number_input("最小斑块像素数", min_value=1, max_value=5000, value=80, step=10)
        amp = st.checkbox("CUDA 混合精度推理", value=True)

    settings = InferenceSettings(
        threshold=float(threshold),
        tile_size=int(tile_size),
        stride=int(stride),
        max_predict_side=int(max_predict_side),
        crop_mode=crop_mode,
        manual_box=manual_box,
        min_component_area=int(min_component_area),
        amp=bool(amp),
    )
    return checkpoint, device_choice, settings


def uploaded_identity(uploaded) -> str:
    return f"{uploaded.name}:{getattr(uploaded, 'size', 0)}"


def settings_signature(checkpoint: str, device_choice: str, settings: InferenceSettings) -> tuple:
    return (
        checkpoint,
        device_choice,
        settings.threshold,
        settings.tile_size,
        settings.stride,
        settings.max_predict_side,
        settings.crop_mode,
        settings.manual_box,
        settings.min_component_area,
        settings.amp,
    )


def result_zip(filename: str, result: dict) -> bytes:
    buffer = io.BytesIO()
    stem = Path(filename).stem
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{stem}_annotated.png", image_bytes(result["annotated"]))
        zf.writestr(f"{stem}_probability.png", image_bytes(result["probability"]))
        zf.writestr(f"{stem}_mask.png", image_bytes(result["mask"]))
        zf.writestr(f"{stem}_depth.png", image_bytes(result["depth"]))
        zf.writestr(f"{stem}_analysis.json", json_bytes(result["summary"]))
    return buffer.getvalue()


def display_result(filename: str, result: dict, key_prefix: str) -> None:
    summary = result["summary"]
    st.subheader(f"检测结果：{filename}")
    cols = st.columns(5)
    cols[0].metric("腐蚀面积占比", f"{summary['pred_area_ratio']:.3f}")
    cols[1].metric("平均深度", f"{summary['mean_pred_depth_mm']:.3f} mm")
    cols[2].metric("最大深度", f"{summary['max_pred_depth_mm']:.3f} mm")
    cols[3].metric("腐蚀斑块数量", f"{summary['component_count']}")
    cols[4].metric("辅助等级", summary["severity"])

    st.markdown(f"<div class='notice'>{summary['analysis']}</div>", unsafe_allow_html=True)
    st.caption(
        f"裁剪方式：{summary['crop_mode']}；裁剪框：{summary['crop_box']}；"
        f"推理尺寸：{summary['inference_size']}；{summary['severity_basis']}。"
    )

    tab_overview, tab_maps, tab_components, tab_export = st.tabs(["结果总览", "热力图与掩膜", "斑块明细", "导出"])
    with tab_overview:
        c1, c2, c3 = st.columns(3)
        c1.image(result["original"], caption="原始图像", width="stretch")
        c2.image(result["crop"], caption="裁剪/推理图像", width="stretch")
        c3.image(result["annotated"], caption="腐蚀区域与深度标注", width="stretch")
    with tab_maps:
        c1, c2, c3 = st.columns(3)
        c1.image(result["probability"], caption="腐蚀概率图", width="stretch")
        c2.image(result["mask"], caption="二值腐蚀掩膜", width="stretch")
        c3.image(result["depth"], caption="腐蚀深度热力图", width="stretch")
    with tab_components:
        if summary["components"]:
            st.dataframe(summary["components"], width="stretch", hide_index=True)
        else:
            st.info("当前阈值下未检测到达到最小面积要求的连通腐蚀斑块。")
    with tab_export:
        stem = Path(filename).stem
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.download_button(
            "下载标注图",
            image_bytes(result["annotated"]),
            f"{stem}_annotated.png",
            "image/png",
            key=f"{key_prefix}_annotated",
            on_click="ignore",
        )
        c2.download_button(
            "下载概率图",
            image_bytes(result["probability"]),
            f"{stem}_probability.png",
            "image/png",
            key=f"{key_prefix}_probability",
            on_click="ignore",
        )
        c3.download_button(
            "下载掩膜图",
            image_bytes(result["mask"]),
            f"{stem}_mask.png",
            "image/png",
            key=f"{key_prefix}_mask",
            on_click="ignore",
        )
        c4.download_button(
            "下载深度图",
            image_bytes(result["depth"]),
            f"{stem}_depth.png",
            "image/png",
            key=f"{key_prefix}_depth",
            on_click="ignore",
        )
        c5.download_button(
            "下载 JSON",
            json_bytes(summary),
            f"{stem}_analysis.json",
            "application/json",
            key=f"{key_prefix}_json",
            on_click="ignore",
        )
        c6.download_button(
            "下载全部",
            result_zip(filename, result),
            f"{stem}_all_results.zip",
            "application/zip",
            key=f"{key_prefix}_all",
            on_click="ignore",
        )


def make_zip(results: list[tuple[str, dict]], rows: list[dict]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.csv", rows_to_csv_bytes(rows))
        for filename, result in results:
            stem = Path(filename).stem
            zf.writestr(f"{stem}/{stem}_annotated.png", image_bytes(result["annotated"]))
            zf.writestr(f"{stem}/{stem}_probability.png", image_bytes(result["probability"]))
            zf.writestr(f"{stem}/{stem}_mask.png", image_bytes(result["mask"]))
            zf.writestr(f"{stem}/{stem}_depth.png", image_bytes(result["depth"]))
            zf.writestr(f"{stem}/{stem}_analysis.json", json_bytes(result["summary"]))
    return buffer.getvalue()


def run_single(model, device, checkpoint: str, device_choice: str, settings: InferenceSettings) -> None:
    uploaded = st.file_uploader(
        "上传需要检测的钢板图像",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=False,
    )
    if uploaded is None:
        st.info("请上传一张图像开始检测。")
        return
    try:
        image = load_image(uploaded)
    except Exception as exc:
        st.error(f"图像读取失败：{exc}")
        return

    input_id = uploaded_identity(uploaded)
    signature = settings_signature(checkpoint, device_choice, settings)
    if st.button("开始检测", type="primary", width="stretch"):
        with st.spinner("正在推理并生成可视化结果..."):
            result = analyze_image(model, device, image, settings)
        # Keep the result visible after download widgets trigger Streamlit reruns.
        st.session_state[SINGLE_RESULT_KEY] = {
            "filename": uploaded.name,
            "input_id": input_id,
            "signature": signature,
            "result": result,
        }

    saved = st.session_state.get(SINGLE_RESULT_KEY)
    if saved and saved["input_id"] == input_id and saved["signature"] == signature:
        display_result(saved["filename"], saved["result"], "single")
    elif saved:
        st.info("当前上传文件或参数已改变，请重新点击“开始检测”生成新的结果。")


def display_batch_results(rows: list[dict], results: list[tuple[str, dict]], zip_bytes: bytes) -> None:
    st.subheader("批量检测汇总")
    st.dataframe(rows, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button(
        "下载 CSV 汇总表",
        rows_to_csv_bytes(rows),
        "corrosion_batch_summary.csv",
        "text/csv",
        key="batch_summary_csv",
        on_click="ignore",
    )
    c2.download_button(
        "批量下载全部结果图",
        zip_bytes,
        "corrosion_batch_results.zip",
        "application/zip",
        key="batch_results_zip",
        on_click="ignore",
    )
    if results:
        st.subheader("结果预览")
        for index, (filename, result) in enumerate(results[:5], start=1):
            display_result(filename, result, f"batch_preview_{index}")


def run_batch(model, device, checkpoint: str, device_choice: str, settings: InferenceSettings) -> None:
    uploaded_files = st.file_uploader(
        "批量上传钢板图像",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.info("请上传多张图像进行批量检测。")
        return
    input_ids = [uploaded_identity(uploaded) for uploaded in uploaded_files]
    signature = settings_signature(checkpoint, device_choice, settings)
    if st.button("开始批量检测", type="primary", width="stretch"):
        rows: list[dict] = []
        results: list[tuple[str, dict]] = []
        progress = st.progress(0)
        status = st.empty()
        for i, uploaded in enumerate(uploaded_files, start=1):
            status.write(f"正在处理：{uploaded.name} ({i}/{len(uploaded_files)})")
            try:
                image = load_image(uploaded)
                result = analyze_image(model, device, image, settings)
            except Exception as exc:
                rows.append({"文件名": uploaded.name, "错误": str(exc)})
                progress.progress(i / len(uploaded_files))
                continue
            rows.append(result_to_row(uploaded.name, result))
            results.append((uploaded.name, result))
            progress.progress(i / len(uploaded_files))
        status.write("批量检测完成。")
        st.session_state[BATCH_RESULT_KEY] = {
            "input_ids": input_ids,
            "signature": signature,
            "rows": rows,
            "results": results,
            "zip_bytes": make_zip(results, rows),
        }

    saved = st.session_state.get(BATCH_RESULT_KEY)
    if saved and saved["input_ids"] == input_ids and saved["signature"] == signature:
        display_batch_results(saved["rows"], saved["results"], saved["zip_bytes"])
    elif saved:
        st.info("当前批量文件或参数已改变，请重新点击“开始批量检测”生成新的结果。")


def model_info(checkpoint: str, device_choice: str, settings: InferenceSettings) -> None:
    st.subheader("模型说明")
    st.markdown(
        """
        本界面用于钢板腐蚀图像的模型辅助分析。模型输出包括腐蚀区域概率、二值掩膜、腐蚀深度估计和连通腐蚀斑块统计。
        外部图像通常没有人工像素级真值标注，因此界面结果应作为可视化检测和辅助判断依据，不作为正式工程验收标准。
        """
    )
    st.write(
        {
            "默认模型": str(DEFAULT_CHECKPOINT),
            "当前权重": checkpoint,
            "设备选择": device_choice,
            "CUDA 可用": bool(torch.cuda.is_available()),
            "阈值": settings.threshold,
            "裁剪模式": settings.crop_mode,
            "Tile size": settings.tile_size,
            "Stride": settings.stride,
            "最大推理边长": settings.max_predict_side,
        }
    )


def main() -> None:
    css()
    hydrate_env_from_secrets()
    st.title("钢板腐蚀检测与深度分析")
    st.markdown(
        "<div class='small-note'>上传钢板图像后，系统会输出腐蚀区域标注、概率图、掩膜图、深度热力图和腐蚀情况分析。</div>",
        unsafe_allow_html=True,
    )
    checkpoint, device_choice, settings = sidebar_settings()
    try:
        model, device = cached_model(checkpoint, device_choice)
    except Exception as exc:
        st.error(f"模型加载失败：{exc}")
        st.stop()

    page = st.tabs(["单图检测", "批量检测", "模型说明"])
    with page[0]:
        run_single(model, device, checkpoint, device_choice, settings)
    with page[1]:
        run_batch(model, device, checkpoint, device_choice, settings)
    with page[2]:
        model_info(checkpoint, device_choice, settings)


if __name__ == "__main__":
    main()
