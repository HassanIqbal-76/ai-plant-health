
import html
import json
import textwrap
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Plant Health Scanner",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = Path("plant_health_mobilenetv2.keras")
CLASS_PATH = Path("class_names.json")
IMG_SIZE = (224, 224)

CARE_NOTES = {
    "healthy": "No disease pattern detected. Keep watering at the soil line, provide good airflow, and check the leaves weekly.",
    "bacterial": "Bacterial infections can spread through splashing water. Remove affected leaves, avoid overhead watering, and disinfect your tools.",
    "early_blight": "A fungal disease that often starts on older leaves. Remove infected leaves, mulch the soil, and rotate crops next season.",
    "late_blight": "This disease can spread quickly in cool, wet weather. Remove and bag infected plants (do not compost them) and ask a local extension office about treatment.",
    "leaf_mold": "Leaf mold thrives in high humidity. Improve ventilation, space plants out, and keep foliage dry.",
    "septoria": "Remove lower infected leaves, mulch to reduce soil splash, and water at the soil line in the morning.",
    "spider": "Spider mites thrive in dry conditions. Check the undersides of leaves for mites or webbing, rinse them gently, and consider an appropriate insecticidal soap.",
    "target": "A fungal leaf spot. Remove infected leaves, improve airflow, and avoid wetting the foliage.",
    "curl": "This virus is commonly spread by whiteflies and has no cure. Remove infected plants, manage whiteflies, and choose resistant varieties next time.",
    "mosaic": "This virus can spread on hands and tools. Remove infected plants, wash hands and tools, and avoid handling healthy plants after infected ones.",
}


# ---------------------------------------------------------------------
# LOAD MODEL AND CLASS NAMES
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained plant health model...")
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH.name} in the repository."
        )

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():
    if not CLASS_PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {CLASS_PATH.name} in the repository."
        )

    with CLASS_PATH.open("r", encoding="utf-8") as file:
        names = json.load(file)

    if not isinstance(names, list) or not names:
        raise ValueError(
            "class_names.json must contain a non-empty JSON list."
        )

    return names


# ---------------------------------------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------------------------------------
def preprocess(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    array = np.asarray(image, dtype=np.float32)

    # MobileNetV2 preprocessing used during model training.
    array = array / 127.5 - 1.0

    return np.expand_dims(array, axis=0)


# ---------------------------------------------------------------------
# FORMAT DIAGNOSIS NAMES
# ---------------------------------------------------------------------
def pretty(class_name):
    """Convert PlantVillage folder names into readable names."""

    name = class_name

    if name.startswith("Pepper__bell___"):
        plant = "Pepper (bell)"
        condition = name[len("Pepper__bell___"):]

    elif name.startswith("Pepper___"):
        plant = "Pepper"
        condition = name[len("Pepper___"):]

    elif name.startswith("Potato___"):
        plant = "Potato"
        condition = name[len("Potato___"):]

    elif name.startswith("Tomato___"):
        plant = "Tomato"
        condition = name[len("Tomato___"):]

    elif name.startswith("Tomato__Tomato_"):
        plant = "Tomato"
        condition = name[len("Tomato__Tomato_"):]

    elif name.startswith("Tomato_"):
        plant = "Tomato"
        condition = name[len("Tomato_"):]

    else:
        pieces = name.replace("___", "__").split("__")
        plant = pieces[0].replace("_", " ").title()
        condition = (
            " ".join(pieces[1:])
            if len(pieces) > 1
            else "Healthy"
        )

    condition = condition.replace("_", " ").strip()

    if not condition:
        condition = "Healthy"

    return plant, condition[:1].upper() + condition[1:]


# ---------------------------------------------------------------------
# CARE RECOMMENDATIONS
# ---------------------------------------------------------------------
def care_note(class_name):
    raw = class_name.lower()

    for key in (
        "healthy",
        "bacterial",
        "early_blight",
        "late_blight",
        "leaf_mold",
        "septoria",
        "spider",
        "target",
        "curl",
        "mosaic",
    ):
        if key in raw:
            return CARE_NOTES[key]

    return (
        "Monitor the plant and consult a local plant expert "
        "for confirmation."
    )


# ---------------------------------------------------------------------
# GENERATE DIAGNOSIS HTML
# ---------------------------------------------------------------------
def make_result_html(rows):

    top_name, top_probability = rows[0]

    plant, condition = pretty(top_name)

    healthy = "healthy" in top_name.lower()

    tone = "#4fe3a0" if healthy else "#ffb454"

    verdict = (
        "Looks healthy"
        if healthy
        else "Possible disease detected"
    )

    percent = float(top_probability) * 100

    progress = max(0.0, min(100.0, percent)) * 3.6

    # Generate the top three prediction bars.
    bar_html = ""

    for index, (name, probability) in enumerate(rows):

        item_plant, item_condition = pretty(name)

        score = max(
            0.0,
            min(100.0, float(probability) * 100)
        )

        fill = (
            "linear-gradient(90deg,#4fe3a0,#b9f26a)"
            if index == 0
            else "rgba(220,235,225,.42)"
        )

        bar_html += f"""
        <div class="bar-row">
            <div class="bar-label">
                <span>
                    {html.escape(item_plant)}
                    ·
                    {html.escape(item_condition)}
                </span>
                <b>{score:.1f}%</b>
            </div>

            <div class="bar-track">
                <div
                    class="bar-fill"
                    style="width:{score:.1f}%;background:{fill};">
                </div>
            </div>
        </div>
        """

    # Build the complete diagnosis card.
    result_html = f"""
    <div class="result-card">

        <div class="verdict-row">

            <div
                class="confidence-ring"
                style="--progress:{progress:.1f}deg;--tone:{tone};">

                <div class="ring-inner">
                    {percent:.0f}<small>%</small>
                </div>

            </div>

            <div class="verdict-copy">

                <span
                    class="verdict-pill"
                    style="--tone:{tone};">

                    {verdict}

                </span>

                <h3>{html.escape(plant)}</h3>

                <p>{html.escape(condition)}</p>

            </div>

        </div>

        <div class="bars">
            {bar_html}
        </div>

        <div class="care-note">

            <strong>What you can do</strong>

            <p>
                {html.escape(care_note(top_name))}
            </p>

        </div>

    </div>
    """

    # IMPORTANT FIX:
    # Remove indentation so Streamlit does not interpret
    # the HTML as an indented Markdown code block.
    return textwrap.dedent(result_html).strip()


# ---------------------------------------------------------------------
# VISUAL DESIGN
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,9..144,500&family=Inter:wght@400;500;600;700&display=swap');

    :root {
      --bg:#07110c;
      --panel:#0e1c15;
      --panel2:#132619;
      --line:rgba(190,255,170,.14);
      --leaf:#b9f26a;
      --mint:#4fe3a0;
      --text:#eef6ea;
      --muted:#9bb2a2;
    }

    html, body, [class*="css"] {
      font-family:'Inter',sans-serif;
    }

    .stApp {
      background:
        radial-gradient(900px 500px at 90% -10%,rgba(185,242,106,.10),transparent 60%),
        radial-gradient(700px 500px at -10% 40%,rgba(79,227,160,.08),transparent 60%),
        var(--bg);
      color:var(--text);
    }

    .block-container {
      max-width:1320px;
      padding-top:2rem;
      padding-bottom:2.5rem;
    }

    [data-testid="stHeader"] {
      background:transparent;
    }

    [data-testid="stToolbar"] {
      right:1rem;
    }

    /* HERO SECTION */

    .hero {
      position:relative;
      overflow:hidden;
      padding:52px 54px 46px;
      margin:0 0 26px;
      border-radius:26px;
      border:1px solid var(--line);
      background:linear-gradient(135deg,#10251a 0%,#0a150f 68%);
      box-shadow:0 24px 65px rgba(0,0,0,.30);
    }

    .hero:after {
      content:"";
      position:absolute;
      width:350px;
      height:350px;
      right:-75px;
      top:-115px;
      border-radius:50%;
      border:1px solid rgba(185,242,106,.18);
      box-shadow:
        0 0 0 28px rgba(185,242,106,.025),
        0 0 0 58px rgba(185,242,106,.02);
      pointer-events:none;
    }

    .brand {
      color:var(--leaf);
      font-size:13px;
      font-weight:700;
      letter-spacing:.07em;
      text-transform:uppercase;
    }

    .brand-dot {
      display:inline-block;
      width:8px;
      height:8px;
      border-radius:50%;
      background:var(--leaf);
      margin-right:9px;
      box-shadow:0 0 14px var(--leaf);
    }

    .hero h1 {
      font-family:'Fraunces',serif;
      font-weight:500;
      font-size:clamp(40px,5.4vw,72px);
      letter-spacing:-1.8px;
      line-height:1.05;
      margin:23px 0 15px;
      color:var(--text);
      max-width:820px;
    }

    .hero h1 em {
      color:var(--leaf);
    }

    .hero .lead {
      color:#bfd1c4;
      font-size:16px;
      line-height:1.75;
      max-width:650px;
      margin:0;
    }

    .chips {
      display:flex;
      flex-wrap:wrap;
      gap:9px;
      margin-top:24px;
    }

    .chips span {
      border:1px solid rgba(255,255,255,.12);
      background:rgba(255,255,255,.045);
      color:#d5e6d9;
      border-radius:99px;
      padding:7px 13px;
      font-size:12px;
    }

    /* MAIN CARDS */

    .st-key-upload_card,
    .st-key-diagnosis_card {
      background:linear-gradient(160deg,#132619,#0e1c15);
      border:1px solid var(--line);
      border-radius:22px;
      padding:24px 25px 22px;
      min-height:100%;
      box-shadow:0 18px 46px rgba(0,0,0,.24);
    }

    .section-title {
      color:var(--text);
      font-family:'Fraunces',serif;
      font-size:28px;
      margin:0 0 4px;
    }

    .section-sub {
      color:var(--muted);
      font-size:13px;
      line-height:1.6;
      margin:0 0 18px;
    }

    /* UPLOADER */

    [data-testid="stFileUploader"] section {
      background:rgba(185,242,106,.035);
      border:1.5px dashed rgba(185,242,106,.38);
      border-radius:15px;
    }

    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] label {
      color:#c5d7ca !important;
    }

    [data-testid="stFileUploader"] button {
      border-radius:10px;
      border:1px solid rgba(185,242,106,.3);
    }

    .st-key-upload_card button[kind="primary"] {
      width:100%;
      min-height:48px;
      border-radius:12px;
      font-weight:700;
      background:linear-gradient(110deg,var(--leaf),var(--mint));
      color:#07130b;
      border:0;
    }

    .st-key-upload_card button[kind="primary"]:hover {
      filter:brightness(1.06);
    }

    /* TIPS */

    .tips {
      display:grid;
      grid-template-columns:repeat(3,minmax(0,1fr));
      gap:9px;
      margin-top:15px;
    }

    .tip {
      background:rgba(255,255,255,.035);
      border:1px solid var(--line);
      border-radius:12px;
      padding:10px;
      color:var(--muted);
      font-size:11px;
      line-height:1.5;
    }

    .tip b {
      display:block;
      color:var(--text);
      font-size:12px;
      margin-bottom:3px;
    }

    /* EMPTY DIAGNOSIS STATE */

    .empty-state {
      min-height:330px;
      border:1px dashed var(--line);
      border-radius:17px;
      display:flex;
      flex-direction:column;
      align-items:center;
      justify-content:center;
      text-align:center;
      padding:25px;
      color:var(--muted);
    }

    .empty-leaf {
      font-size:38px;
      margin-bottom:10px;
      opacity:.8;
    }

    .empty-state h3 {
      color:var(--text);
      font-family:'Fraunces',serif;
      font-weight:500;
      font-size:23px;
      margin:0 0 6px;
    }

    .empty-state p {
      color:var(--muted);
      font-size:13px;
      max-width:280px;
      line-height:1.6;
      margin:0;
    }

    /* DIAGNOSIS RESULTS */

    .result-card {
      color:var(--text);
    }

    .verdict-row {
      display:flex;
      align-items:center;
      gap:20px;
      margin:8px 0 24px;
    }

    .confidence-ring {
      width:108px;
      height:108px;
      flex:0 0 108px;
      border-radius:50%;
      display:grid;
      place-items:center;
      background:
        conic-gradient(
          var(--tone) var(--progress),
          rgba(255,255,255,.08) 0
        );
      box-shadow:0 0 35px rgba(79,227,160,.10);
    }

    .ring-inner {
      width:86px;
      height:86px;
      border-radius:50%;
      background:#0e1c15;
      display:flex;
      align-items:center;
      justify-content:center;
      font-family:'Fraunces',serif;
      font-size:32px;
      color:var(--tone);
      font-weight:600;
    }

    .ring-inner small {
      font-family:'Inter',sans-serif;
      font-size:14px;
      margin-left:1px;
    }

    .verdict-pill {
      display:inline-block;
      font-size:12px;
      font-weight:700;
      color:var(--tone);
      background:rgba(255,255,255,.045);
      border:1px solid var(--tone);
      padding:5px 11px;
      border-radius:999px;
    }

    .verdict-copy h3 {
      font-family:'Fraunces',serif;
      font-size:32px;
      font-weight:500;
      color:var(--text);
      margin:9px 0 0;
      line-height:1.1;
    }

    .verdict-copy p {
      color:#c3d5c8;
      font-size:15px;
      margin:4px 0 0;
    }

    /* TOP THREE PREDICTIONS */

    .bars {
      display:grid;
      gap:14px;
      margin:0 0 20px;
    }

    .bar-label {
      display:flex;
      justify-content:space-between;
      gap:12px;
      font-size:12px;
      color:#c9d9ce;
      margin-bottom:6px;
    }

    .bar-label b {
      color:var(--text);
      white-space:nowrap;
      font-variant-numeric:tabular-nums;
    }

    .bar-track {
      height:8px;
      border-radius:99px;
      background:rgba(255,255,255,.07);
      overflow:hidden;
    }

    .bar-fill {
      height:100%;
      border-radius:99px;
    }

    /* CARE RECOMMENDATIONS */

    .care-note {
      background:rgba(255,255,255,.04);
      border:1px solid var(--line);
      border-left:3px solid var(--mint);
      border-radius:14px;
      padding:14px 16px;
    }

    .care-note strong {
      color:var(--text);
      font-size:13px;
    }

    .care-note p {
      color:#c0d1c5;
      font-size:13px;
      line-height:1.65;
      margin:6px 0 0;
    }

    /* DISCLAIMER AND FOOTER */

    .disclaimer {
      color:var(--muted);
      font-size:11px;
      line-height:1.6;
      margin:15px 2px 0;
    }

    .footer {
      text-align:center;
      color:var(--muted);
      font-size:12px;
      padding:27px 0 5px;
      line-height:1.7;
    }

    .footer b {
      font-family:'Fraunces',serif;
      color:var(--leaf);
      font-size:17px;
      font-weight:500;
    }

    /* MOBILE RESPONSIVENESS */

    @media(max-width:800px) {

      .block-container {
        padding:1rem 1rem 2rem;
      }

      .hero {
        padding:34px 24px;
      }

      .hero h1 {
        letter-spacing:-1px;
      }

      .tips {
        grid-template-columns:1fr;
      }

      .st-key-upload_card,
      .st-key-diagnosis_card {
        padding:19px 17px;
      }

      .verdict-row {
        align-items:flex-start;
        gap:14px;
      }

      .confidence-ring {
        width:88px;
        height:88px;
        flex-basis:88px;
      }

      .ring-inner {
        width:70px;
        height:70px;
        font-size:27px;
      }

      .verdict-copy h3 {
        font-size:26px;
      }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# HERO SECTION
# ---------------------------------------------------------------------
st.markdown(
    """
    <section class="hero">

        <div class="brand">
            <span class="brand-dot"></span>
            Plant Health Scanner
        </div>

        <h1>
            See what your plant
            <em>can't tell you.</em>
        </h1>

        <p class="lead">
            Upload a photo of a leaf and get an AI-powered check
            of its health. The MobileNetV2 model looks for
            15 conditions across pepper, potato and tomato plants.
        </p>

        <div class="chips">
            <span>MobileNetV2</span>
            <span>15 conditions</span>
            <span>Results in seconds</span>
        </div>

    </section>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# MAIN TWO-COLUMN INTERFACE
# ---------------------------------------------------------------------
left, right = st.columns(2, gap="large")


# ---------------------------------------------------------------------
# LEFT COLUMN: IMAGE UPLOAD
# ---------------------------------------------------------------------
with left:

    with st.container(key="upload_card"):

        st.markdown(
            """
            <h2 class="section-title">Upload a leaf</h2>

            <p class="section-sub">
                Choose a clear photo from your device.
                One leaf, in focus, works best.
            </p>
            """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Choose a leaf photo",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=False,
            help="Supported formats: JPG, JPEG, PNG and WEBP.",
        )

        if uploaded_file is not None:

            try:
                uploaded_image = Image.open(
                    uploaded_file
                ).convert("RGB")

                st.image(
                    uploaded_image,
                    caption="Selected leaf image",
                    use_container_width=True,
                )

            except Exception:

                uploaded_image = None

                st.error(
                    "That image could not be opened. "
                    "Please choose another image."
                )

        else:
            uploaded_image = None

        analyze_clicked = st.button(
            "Analyze leaf",
            type="primary",
            use_container_width=True,
            disabled=uploaded_image is None,
        )

        st.markdown(
            """
            <div class="tips">

                <div class="tip">
                    <b>Good light</b>
                    Use daylight and avoid harsh shadows.
                </div>

                <div class="tip">
                    <b>Fill the frame</b>
                    Let the leaf take up most of the photo.
                </div>

                <div class="tip">
                    <b>Clear focus</b>
                    Avoid blurry images and busy backgrounds.
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# RIGHT COLUMN: DIAGNOSIS
# ---------------------------------------------------------------------
with right:

    with st.container(key="diagnosis_card"):

        st.markdown(
            """
            <h2 class="section-title">Diagnosis</h2>

            <p class="section-sub">
                Your three most likely matches and their
                model confidence scores.
            </p>
            """,
            unsafe_allow_html=True,
        )

        result_placeholder = st.empty()

        if "plant_scan_result" not in st.session_state:
            st.session_state.plant_scan_result = None

        # Run the AI model when the user clicks Analyze.
        if analyze_clicked and uploaded_image is not None:

            try:

                with st.spinner("Analyzing your leaf..."):

                    model = load_model()

                    class_names = load_class_names()

                    if model.output_shape[-1] != len(class_names):

                        raise ValueError(
                            f"The model has {model.output_shape[-1]} outputs, "
                            f"but class_names.json contains "
                            f"{len(class_names)} names."
                        )

                    probabilities = model.predict(
                        preprocess(uploaded_image),
                        verbose=0,
                    )[0]

                    top_indices = np.argsort(
                        probabilities
                    )[::-1][:3]

                    rows = [
                        (
                            class_names[int(index)],
                            float(probabilities[int(index)]),
                        )
                        for index in top_indices
                    ]

                    st.session_state.plant_scan_result = (
                        make_result_html(rows)
                    )

            except Exception as error:

                st.session_state.plant_scan_result = None

                st.error(
                    f"Could not analyze the image: {error}"
                )

        # Display the diagnosis results.
        if st.session_state.plant_scan_result:

            result_placeholder.markdown(
                st.session_state.plant_scan_result,
                unsafe_allow_html=True,
            )

        else:

            result_placeholder.markdown(
                textwrap.dedent(
                    """
                    <div class="empty-state">

                        <div class="empty-leaf">🌱</div>

                        <h3>Your results will appear here</h3>

                        <p>
                            Upload a clear photo of a single leaf,
                            then press Analyze leaf.
                        </p>

                    </div>
                    """
                ).strip(),
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <p class="disclaimer">
                Confidence scores show how strongly the model
                favors a result. They are not guaranteed probabilities
                or a professional diagnosis.
            </p>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="footer">

        <b>Plant Health Scanner</b>

        <br>

        An educational AI prototype built with
        TensorFlow and MobileNetV2.

    </div>
    """,
    unsafe_allow_html=True,
)
