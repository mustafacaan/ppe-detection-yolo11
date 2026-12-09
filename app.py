"""Streamlit app: construction PPE detection with a fine-tuned YOLO11n model (weights/best.pt)."""
import io
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "weights" / "best.pt"  # fine-tuned model, not the original yolo11n.pt
SAMPLES = ROOT / "samples"

st.set_page_config(page_title="PPE Detection – YOLO11n", page_icon="🦺", layout="wide")
# hide the Streamlit menu (theme, print, screencast) and the toolbar icons, they are not needed here
st.markdown(
    """<style>
    [data-testid="stMainMenu"], [data-testid="stToolbarActions"],
    [data-testid="stStatusWidget"], [data-testid="stAppDeployButton"],
    [data-testid="stDecoration"] {display: none !important;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    yolo = YOLO(str(WEIGHTS))
    yolo.predict(Image.new("RGB", (640, 640)), imgsz=640, verbose=False)  # warm-up, so the first real image is not slow
    return yolo


model = load_model()
CLASS_NAMES = [model.names[i] for i in range(len(model.names))]

st.title("🦺 Construction PPE Detection", anchor=False)
st.write(
    "Upload a photo from a construction site. A YOLO11n model fine-tuned on the "
    "Ultralytics Construction-PPE dataset finds workers and their protective equipment "
    "(helmet, vest, gloves, boots, goggles) and also missing equipment like `no_helmet`."
)

with st.sidebar:
    st.header("Settings", anchor=False)
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="Boxes with a lower confidence are not shown.")
    iou = st.slider("NMS IoU threshold", 0.30, 0.90, 0.70, 0.05,
                    help="Overlapping boxes of the same class above this IoU are merged.")

uploaded = st.file_uploader("Upload an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])
sample_files = sorted(SAMPLES.glob("*.jpg"))
has_upload = uploaded is not None
sample_name = st.selectbox(
    "...or pick one of the test images (held-out, never used for training)",
    ["-"] if has_upload else ["-"] + [p.name for p in sample_files],
    disabled=has_upload,  # the uploaded file is used; remove it to pick a test image
)

image, image_name = None, None
if uploaded is not None:
    try:
        image = Image.open(uploaded)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image_name = Path(uploaded.name).stem
        image_label = f"Uploaded file: {uploaded.name}"
    except Exception:  # broken or fake image files
        st.error("This file could not be read as an image. Please upload a JPG or PNG file.")
        st.stop()
elif sample_name != "-":
    image = Image.open(SAMPLES / sample_name).convert("RGB")
    image_name = Path(sample_name).stem
    image_label = f"Test image: {sample_name}"

if image is None:
    st.info("Upload an image or choose a test image to start.")
    st.stop()

if min(image.size) < 32:
    st.error(f"The image is too small ({image.size[0]}×{image.size[1]} px). Please use a bigger photo.")
    st.stop()

t0 = time.perf_counter()
result = model.predict(image, conf=conf, iou=iou, imgsz=640, verbose=False)[0]
elapsed_ms = (time.perf_counter() - t0) * 1000

annotated = Image.fromarray(result.plot()[..., ::-1])  # plot() gives BGR
n_objects = len(result.boxes)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original image", anchor=False)
    st.image(image, width="stretch", caption=image_label)
with col2:
    st.subheader("Detected objects", anchor=False)
    st.image(annotated, width="stretch")

m1, m2, m3 = st.columns(3)
m1.metric("Total detected objects", n_objects)
m2.metric("Persons", sum(CLASS_NAMES[int(c)] == "Person" for c in result.boxes.cls))
m3.metric("Inference time", f"{elapsed_ms:.0f} ms")

if n_objects:
    rows = []
    for box, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        rows.append({"label": CLASS_NAMES[int(c)], "confidence": round(p, 3),
                     "x1": int(box[0]), "y1": int(box[1]), "x2": int(box[2]), "y2": int(box[3])})
    table = pd.DataFrame(rows).sort_values("confidence", ascending=False).reset_index(drop=True)

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Detections (label, confidence, box in pixels)", anchor=False)
        st.dataframe(table, width="stretch", height=300)
    with right:
        st.subheader("Count per class", anchor=False)
        st.dataframe(table["label"].value_counts().rename("count"), width="stretch")

    missing = table[table["label"].str.startswith("no_")]["label"].value_counts()
    if len(missing):
        st.warning("Missing PPE found: " + ", ".join(f"{k} × {v}" for k, v in missing.items()))
    else:
        st.success("No missing-PPE classes (no_helmet, no_vest, ...) were detected.")

if "Person" not in [CLASS_NAMES[int(c)] for c in result.boxes.cls]:
    st.warning(
        "No person was detected. The model was trained only on construction-site photos with workers, "
        "so for other kinds of images (or very small people) the result is not reliable."
    )

buf = io.BytesIO()
annotated.save(buf, format="PNG")
st.download_button("⬇️ Download the result image", buf.getvalue(),
                   file_name=f"{image_name}_detections.png", mime="image/png")

st.caption(
    "Dataset: Ultralytics Construction-PPE (CC BY 4.0). Pretrained weights and library: "
    "Ultralytics YOLO11 (AGPL-3.0). For learning purposes only, not a real safety system."
)
