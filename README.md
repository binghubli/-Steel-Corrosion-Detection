# -Steel-Corrosion-Detection

Steel plate corrosion detection and depth estimation app (Streamlit).

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create a new app.
2. Repository: `binghubli/-Steel-Corrosion-Detection`, Branch: `main`.
3. Main file path:

```text
code/corrosion_visual_app.py
```

4. In **Advanced settings -> Secrets**, set:

```toml
CORROSION_CHECKPOINT_URL = "https://github.com/binghubli/-Steel-Corrosion-Detection/releases/download/v1.0/best_model.pth"
CORROSION_CHECKPOINT_SHA256 = "C59EFE89CE34EC801E1A2D290A9F414AE2AE50BC49286263452CC431DD21D2BD"
```

## Notes

- Model weight (~187MB) is not stored in GitHub repo. The app supports downloading the checkpoint from `CORROSION_CHECKPOINT_URL`.
- System packages and Python dependencies for Streamlit Cloud are already included in:
  - `packages.txt`
  - `requirements.txt`
  - `.streamlit/config.toml`
