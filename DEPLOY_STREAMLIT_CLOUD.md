# Streamlit Community Cloud 部署说明

本项目已适配 Streamlit Cloud，入口脚本为：

- `code/corrosion_visual_app.py`

## 1. 准备仓库

1. 将项目推送到 GitHub 仓库（建议公开仓库，私有仓库也可）。
2. 已新增以下云部署文件（无需再手动创建）：
   - `requirements.txt`
   - `packages.txt`
   - `.streamlit/config.toml`
   - `.streamlit/secrets.toml.example`
3. 建议使用“轻量部署仓库”（只放推理与界面代码），不要把训练数据/中间结果整包上传。
   - 当前工程本地体量较大（`runs` 约 2.79GB，`data` 约 0.245GB），不适合直接作为云部署仓库。
   - 推荐最小保留：`code/`、`requirements.txt`、`packages.txt`、`.streamlit/`、部署说明文档。

## 2. 模型权重准备（重点）

当前最优权重文件约 187MB，超过 GitHub 单文件 100MB 常规限制。推荐使用 **外部直链下载**：

1. 将 `best_model.pth` 上传到可直链下载的位置（例如 Hugging Face、对象存储、网盘直链等）。
2. 可选：计算权重 SHA256，用于下载校验：

```powershell
Get-FileHash -Algorithm SHA256 "runs\hparam_control\batch_4_e40_lr5e-5\best_model.pth"
```

应用已支持环境变量：

- `CORROSION_CHECKPOINT_URL`：权重下载链接（推荐）
- `CORROSION_CHECKPOINT_SHA256`：可选，下载后校验
- `CORROSION_CHECKPOINT`：本地权重路径（若仓库中已包含权重）

## 3. 在 Streamlit Cloud 创建应用

1. 打开 [https://share.streamlit.io/](https://share.streamlit.io/) 并登录 GitHub。
2. 点击 **New app**。
3. 选择你的仓库和分支。
4. `Main file path` 填：

```text
code/corrosion_visual_app.py
```

5. 点击 **Advanced settings**，在 Secrets 中填入（示例）：

```toml
CORROSION_CHECKPOINT_URL = "https://your-file-host/best_model.pth"
CORROSION_CHECKPOINT_SHA256 = "your_sha256_optional"
```

6. 点击 **Deploy**。

## 4. 部署后验证

1. 上传 1 张测试图，确认可输出：
   - 腐蚀标注图
   - 概率图
   - 二值掩膜
   - 深度热力图
   - JSON 分析结果
2. 若加载失败，先查看 Streamlit Cloud 的 `Manage app -> Logs`。

## 5. 常见问题

1. `模型权重不存在`  
   - 未配置 `CORROSION_CHECKPOINT_URL`，或链接不可访问。

2. 下载慢或失败  
   - 更换更稳定的文件托管源。

3. 中文标注显示异常  
   - 本项目已在 `packages.txt` 增加 `fonts-noto-cjk`，通常可解决。
