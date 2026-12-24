import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Workplace Safety", layout="wide")
st.title("🦺 AI Workplace Safety Monitor")

WEIGHTS = Path(__file__).resolve().parent / "best.pt"

if not WEIGHTS.is_file():
    st.error(f"Model not found: {WEIGHTS}")
    st.stop()

@st.cache_resource
def load_model():
    return YOLO(str(WEIGHTS))

model = load_model()

uploaded = st.file_uploader(
    "Upload a photo or video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
)

if uploaded and st.button("Run detection"):
    if Path(uploaded.name).suffix.lower() in {".jpg", ".jpeg", ".png"}:
        frame = cv2.imdecode(
            np.frombuffer(uploaded.getvalue(), np.uint8),
            cv2.IMREAD_COLOR
        )
        if frame is None:
            st.error("Could not read image.")
            st.stop()

        result = model.predict(
            frame, device="cpu", imgsz=320, verbose=False
        )[0]
        st.image(result.plot()[:, :, ::-1], caption="Safety detections")

    else:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / ("input" + Path(uploaded.name).suffix)
            output = Path(folder) / "annotated.mp4"
            source.write_bytes(uploaded.getvalue())

            cap = cv2.VideoCapture(str(source))
            writer = None

            try:
                for i in range(180):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if i % 3:
                        continue

                    result = model.predict(
                        frame, device="cpu", imgsz=320, verbose=False
                    )[0]
                    annotated = result.plot()

                    if writer is None:
                        h, w = annotated.shape[:2]
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        if not np.isfinite(fps) or fps <= 0:
                            fps = 25
                        writer = cv2.VideoWriter(
                            str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps / 3, (w, h)
                        )
                        if not writer.isOpened():
                            raise RuntimeError("Cannot write MP4.")

                    writer.write(annotated)
            finally:
                cap.release()
                if writer is not None:
                    writer.release()

            if output.is_file() and output.stat().st_size > 0:
                st.download_button(
                    "Download annotated video",
                    output.read_bytes(),
                    file_name="Safety_Annotated.mp4",
                    mime="video/mp4"
                )
