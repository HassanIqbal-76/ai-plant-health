
import json
import html
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Plant Health Scanner",
    page_icon="🌿",
    layout="wide"
)

MODEL_PATH = Path("plant_health_mobilenetv2.keras")
CLASS_PATH = Path("class_names.json")
IMG_SIZE = (224, 224)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,0..144,500&family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(900px 500px at 90% -10%, rgba(185,242,106,.10), transparent 60%),
        radial-gradient(700px 500px at -10% 40%, rgba(79,227,160,.08), transparent 60%),
        #07110c;
    color: #eef6ea;
    font-family: 'Inter', sans-serif;
}
header[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}
#MainMenu, footer {
    visibility: hidden;
}
.hero {
    position: relative;
    overflow: hidden;
    padding: 55px 48px;
    border-radius: 26px;
    border: 1px solid rgba(190,255,170,.12);
    background: linear-gradient(135deg,#0f2318,#0a150f);
    box-shadow: 0 25px 70px rgba(0,0,0,.35);
    margin-bottom: 28px;
}
.brand {
    color: #b9f26a;
    font-weight: 700;
    font-size: 15px;
}
.hero h1 {
    font-family: 'Fraunces', serif;
    font-size: clamp(38px,6vw,72px);
    font-weight: 500;
    line-height: 1.05;
    color: #eef6ea;
    margin: 24px 0 16px;
}
.hero h1 em {
    color: #b9f26a;
}
.hero p {
    color: #bfd1c4;
    font-size: 16px;
    line-height: 1.8;
    max-width: 620px;
}
.chips span {
    display: inline-block;
    padding: 8px 14px;
    margin: 12px 7px 0 0;
    border-radius: 30px;
    font-size: 12px;
    color: #d5e6d9;
    background: rgba(255,255,255,.05);
    border: 1px solid rgba(255,255,255,.09);
}
.panel {
    background: linear-gradient(160deg,#132619,#0e1c15);
    border: 1px solid rgba(190,255,170,.12);
    border-radius: 22px;
    padding: 25px;
    min-height: 300px;
}
.panel h2 {
    font-family: 'Fraunces',serif;
    font-weight: 500;
    color: #eef6ea;
}
.sub {
    color: #9bb2a2;
    font-size: 13px;
    margin-bottom: 20px;
}
.stButton > button {
    border-radius: 13px;
    min-height: 48px;
    font-weight: 700;
    background: linear-gradient(110deg,#b9f26a,#4fe3a0);
    color: #07130b;
    border: none;
    width: 100%;
}
.stButton > button:hover {
    border: none;
    color: #07130b;
    box-shadow: 0 8px 28px rgba(120,240,120,.25);
}
div[data-testid="stFileUploader"] {
    background: rgba(185,242,106,.03);
    border: 1px dashed rgba(185,242,106,.35);
    border-radius: 15px;
    padding: 12px;
}
div[data-testid="stFileUploader"] label,
.stMarkdown, p, label {
    color: #d5e6d9;
}
.result-card {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(190,255,170,.14);
    border-radius: 18px;
    padding: 22px;
}
.verdict {
    color: #b9f26a;
    font-size: 13px;
    font-weight: 700;
}
.plant {
    font-family: 'Fraunces',serif;
    color: #eef6ea;
    font-size: 32px;
    margin-top: 8px;
}
.condition {
    color: #c3d5c8;
    font-size: 17px;
    margin-bottom: 20px;
}
.care {
    background: rgba(255,255,255,.04);
    border-left: 3px solid #4fe3a0;
    border-radius: 12px;
    padding: 15px;
    margin-top: 22px;
    color: #c0d1c5;
    line-height: 1.7;
}
.care b {
    color: #eef6ea;
}
div[data-testid="stProgress"] > div > div {
    background-color: #b9f26a;
}
.tips {
    color: #9bb2a2;
    font-size: 12px;
    line-height: 1.8;
    margin-top: 15px;
}
.footer {
    text-align: center;
    color: #9bb2a2;
    font-size: 12px;
    padding: 30px 0 10px;
}
@media(max-width:700px) {
    .hero {padding:30px 22px;}
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL AND CLASS NAMES
# --------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)

try:
    model = load_model()
    class_names = load_classes()

    if model.output_shape[-1] != len(class_names):
        st.error("Model output and class names do not match.")
        st.stop()

except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.info("Check that the model and class_names.json are in the repository root.")
    st.stop()

# --------------------------------------------------
# DISEASE CARE INFORMATION
# --------------------------------------------------
CARE_NOTES = {
    "healthy": "No disease pattern detected. Keep watering at the soil line, provide good airflow, and check leaves weekly.",
    "bacterial": "Remove affected leaves, avoid overhead watering, and disinfect gardening tools.",
    "early_blight": "Remove infected leaves, mulch the soil, and rotate crops next season.",
    "late_blight": "Remove and bag infected plants. Do not compost them. Seek local agricultural advice.",
    "leaf_mold": "Improve ventilation, space plants out, and keep foliage dry.",
    "septoria": "Remove lower infected leaves, mulch to prevent soil splash, and water in the morning.",
    "spider": "Rinse the undersides of leaves and consider suitable insecticidal soap.",
    "target": "Remove infected leaves, improve airflow, and avoid wetting foliage.",
    "curl": "Control whiteflies and remove severely affected plants. Consider resistant varieties.",
    "mosaic": "Remove infected plants and disinfect hands and tools to reduce virus spread."
}

def pretty(name):
    if name.startswith("Pepper__bell___"):
        plant = "Pepper (bell)"
        condition = name[len("Pepper__bell___"):]
    elif name.startswith("Potato___"):
        plant = "Potato"
        condition = name[len("Potato___"):]
    elif name.startswith("Tomato__"):
        plant = "Tomato"
        condition = name[len("Tomato__"):]
    elif name.startswith("Tomato_"):
        plant = "Tomato"
        condition = name[len("Tomato_"):]
    else:
        plant = "Plant"
        condition = name

    return plant, condition.replace("_", " ").strip().capitalize()

def care_note(raw):
    raw = raw.lower()

    for key in CARE_NOTES:
        if key in raw:
            return CARE_NOTES[key]

    return "Monitor the plant and consult a local plant expert for confirmation."

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
def predict(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32)
    arr = arr / 127.5 - 1.0
    arr = np.expand_dims(arr, axis=0)

    predictions = model.predict(arr, verbose=0)[0]
    top_indices = np.argsort(predictions)[::-1][:3]

    return [
        (class_names[i], float(predictions[i]))
        for i in top_indices
    ]

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="brand">● PLANT HEALTH SCANNER</div>
    <h1>See what your plant <em>can't tell you.</em></h1>
    <p>
        Snap a photo of a leaf and get an instant read on its health.
        A MobileNetV2 vision model checks it against 15 known conditions
        across pepper, potato and tomato plants.
    </p>
    <div class="chips">
        <span>MobileNetV2</span>
        <span>15 conditions</span>
        <span>Results in seconds</span>
    </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("## Upload a leaf")
    st.markdown(
        '<div class="sub">Drop in a photo or use your camera. One clear leaf works best.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a leaf photo",
        type=["jpg", "jpeg", "png"]
    )

    camera_file = st.camera_input("Or take a photo")

    st.markdown("""
    <div class="tips">
    <b>Good light</b> — Use daylight, avoid harsh shadows.<br>
    <b>Fill the frame</b> — The leaf should take most of the photo.<br>
    <b>Plain background</b> — A hand or sheet of paper works well.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("## Diagnosis")
    st.markdown(
        '<div class="sub">The three most likely matches, with model confidence.</div>',
        unsafe_allow_html=True
    )

    image_file = camera_file if camera_file is not None else uploaded_file

    if image_file is None:
        st.markdown("""
        <div class="result-card" style="text-align:center;padding:65px 15px;">
            <div style="font-size:45px;">🌿</div>
            <h3 style="color:#eef6ea;">Your results will appear here</h3>
            <p style="color:#9bb2a2;">
            Upload a clear photo of a single leaf to begin.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        image = Image.open(image_file)
        st.image(image, caption="Selected leaf image", use_container_width=True)

        if st.button("🌱 Analyze leaf"):
            with st.spinner("Analyzing your leaf..."):
                try:
                    results = predict(image)
                    raw, confidence = results[0]
                    plant, condition = pretty(raw)
                    healthy = "healthy" in raw.lower()

                    verdict = "Looks healthy" if healthy else "Possible disease detected"
                    color = "#4fe3a0" if healthy else "#ffb454"

                    st.markdown(f"""
                    <div class="result-card">
                        <div class="verdict" style="color:{color};">
                            {verdict}
                        </div>
                        <div class="plant">{html.escape(plant)}</div>
                        <div class="condition">{html.escape(condition)}</div>
                        <h2 style="color:{color};">
                            {confidence * 100:.1f}%
                        </h2>
                        <p style="color:#9bb2a2;">Top prediction confidence</p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("### Top 3 predictions")

                    for name, probability in results:
                        p, c = pretty(name)
                        st.markdown(
                            f"**{html.escape(p)} · {html.escape(c)}** — {probability*100:.1f}%"
                        )
                        st.progress(min(max(probability, 0.0), 1.0))

                    st.markdown(f"""
                    <div class="care">
                        <b>What you can do</b><br>
                        {html.escape(care_note(raw))}
                    </div>
                    """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("""
<div class="footer">
    <b style="color:#b9f26a;font-size:17px;">Plant Health Scanner</b><br>
    Educational prototype built with TensorFlow, MobileNetV2 and Streamlit.<br>
    Confidence scores are model estimates, not guaranteed probabilities or professional diagnoses.
</div>
""", unsafe_allow_html=True)
