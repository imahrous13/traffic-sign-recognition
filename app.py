"""Run from the project folder with: python -m streamlit run app.py
Target Python: 3.13
Dependencies: see requirements.txt
Deployed models: E8 (models/best_model.keras) and E7 (models/model_e7.keras).
"""

import json
from pathlib import Path
from time import perf_counter
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="wide")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
TEST = ROOT / "data" / "GTSRB" / "Final_Test" / "Images"
SAMPLE_DIR = ROOT / "samples"
RESULTS = ROOT / "results"

# Fixed results from the final notebook. E8 is the selected model.
MODEL_SPECS = {
    "E8": {
        "experiment": "E8 - Improved CNN, batch size 32",
        "architecture": "Improved CNN",
        "path": MODEL_DIR / "best_model.keras",
        "validation_accuracy": 99.07,
        "validation_macro_f1": 98.47,
        "test_accuracy": 97.92,
        "test_macro_f1": 96.10,
    },
    "E7": {
        "experiment": "E7 - MobileNetV2 fine-tuned",
        "architecture": "Fine-tuned MobileNetV2",
        "path": MODEL_DIR / "model_e7.keras",
        "validation_accuracy": 96.60,
        "validation_macro_f1": 95.92,
        "test_accuracy": None,
        "test_macro_f1": None,
    },
}
MODEL_ORDER = ["E8", "E7"]

# These labels follow the GTSRB class IDs in the final notebook.
CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 metric tons prohibited", "No entry",
    "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 metric tons",
]

# Each sample is copied from the local test set into samples/.
SAMPLES = {
    "Stop": "09839.ppm",
    "Keep right": "01685.ppm",
    "Speed limit 30": "10841.ppm",
    "Road work": "05277.ppm",
    "Pedestrians": "06612.ppm",
    "No entry": "00441.ppm",
}


def available_model_ids():
    return [model_id for model_id in MODEL_ORDER if MODEL_SPECS[model_id]["path"].is_file()]


def check_config(model_id):
    """Check the shared class names and the E8 configuration."""
    names_path = ROOT / "class_names.json"
    if names_path.exists() and json.loads(names_path.read_text(encoding="utf-8")) != CLASS_NAMES:
        raise ValueError("The class names differ from the notebook. Check class_names.json.")
    if model_id != "E8":
        return
    config_path = ROOT / "preprocessing_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not str(config.get("best_experiment", "")).startswith("E8 -"):
            raise ValueError("Use the model and configuration from the final E8 run.")
        expected = {"input_height": 64, "input_width": 64, "input_channels": 3,
                    "color_format": "RGB", "num_classes": 43, "class_labels": CLASS_NAMES,
                    "normalization": "divide by 255.0", "model_preprocessing": "none"}
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"Check {key} in preprocessing_config.json.")


def validate_model(model, model_id):
    """Validate the loaded architecture for the selected model."""
    from tensorflow import keras

    if model.input_shape[1:] != (64, 64, 3) or model.output_shape[-1] != 43:
        raise ValueError("Expected a 64 x 64 RGB input and 43 output classes.")
    if model.layers[-1].activation.__name__ != "softmax":
        raise ValueError("Expected a softmax output layer.")

    if model_id == "E8":
        if model.count_params() != 777835 or model.get_layer("last_conv") is None:
            raise ValueError("Check that this file is the final E8 Improved CNN model.")
        return

    if model_id != "E7":
        raise ValueError("Unknown model: " + str(model_id))
    if model.count_params() != 2313067 or model.layers[-1].name != "predictions":
        raise ValueError("Check that this file is the final E7 MobileNetV2 model.")
    base = model.get_layer("mobilenetv2")
    if not base.trainable or base.output_shape[1:] != (2, 2, 1280):
        raise ValueError("E7 must be the fine-tuned MobileNetV2 model, not the frozen E6 model.")
    if not any(isinstance(layer, keras.layers.Rescaling) for layer in model.layers):
        raise ValueError("E7 must contain its internal Rescaling layer.")


@st.cache_resource(show_spinner="Loading the selected traffic sign model…")
def load_model(model_id, path, modified):
    from tensorflow import keras

    model = keras.models.load_model(path, compile=False)
    validate_model(model, model_id)
    return model


def prepare_image(source):
    with Image.open(source) as image:
        if image.width * image.height > 20_000_000:
            raise ValueError("Use a cropped image smaller than 20 megapixels.")
        original = ImageOps.exif_transpose(image).convert("RGB")
    small = original.resize((64, 64), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype="float32") / 255.0
    return original, small, pixels[np.newaxis]


def predict(model, batch):
    start = perf_counter()
    scores = model(batch, training=False).numpy()[0]
    elapsed = (perf_counter() - start) * 1000
    if not np.isfinite(scores).all() or scores.min() < 0 or not np.isclose(scores.sum(), 1):
        raise ValueError("The model returned invalid probabilities.")
    return scores, elapsed


def gradcam_targets(model, model_id):
    """Return the final convolutional target and one preceding fallback."""
    from tensorflow import keras

    if model_id == "E8":
        layers = model.layers
        final_conv = model.get_layer("last_conv")
        final_index = layers.index(final_conv)
        previous_convs = [
            layer for layer in layers[:final_index]
            if isinstance(layer, keras.layers.Conv2D)
        ]
        if not previous_convs:
            raise ValueError("No preceding convolution layer was found.")
        return [
            {"name": final_conv.name, "inside": None},
            {"name": previous_convs[-1].name, "inside": None},
        ]

    if model_id == "E7":
        return [
            {"name": "out_relu", "inside": "mobilenetv2"},
            {"name": "block_16_project", "inside": "mobilenetv2"},
        ]

    raise ValueError("Unknown model for Grad-CAM: " + str(model_id))


def build_gradcam_parts(model, target):
    """Build the path to one feature map and the layers after it."""
    from tensorflow import keras

    inputs = keras.Input(shape=(64, 64, 3))
    x = inputs
    name = target["name"]
    inside = target["inside"]

    if inside is None:
        layers = model.layers
        target_layer = model.get_layer(name)
        target_index = layers.index(target_layer)
        for layer in layers[:target_index + 1]:
            x = layer(x, training=False)
        tail_layers = layers[target_index + 1:-1]
    else:
        base = model.get_layer(inside)
        base_index = model.layers.index(base)
        for layer in model.layers[:base_index]:
            x = layer(x, training=False)
        target_layer = base.get_layer(name)
        base_prefix = keras.Model(base.input, target_layer.output)
        x = base_prefix(x, training=False)
        tail_layers = list(model.layers[base_index + 1:-1])
        if target_layer.name != base.layers[-1].name:
            base_tail = keras.Model(target_layer.output, base.output)
            tail_layers = [base_tail] + tail_layers

    final_weights, final_bias = model.layers[-1].get_weights()
    return keras.Model(inputs, x), tail_layers, final_weights, final_bias


def run_gradcam_target(model, batch, scores, target):
    """Run verified Grad-CAM for one architecture-specific feature map."""
    import tensorflow as tf

    conv_model, tail_layers, final_weights, final_bias = build_gradcam_parts(model, target)
    kernel = tf.constant(final_weights, dtype=tf.float32)
    bias = tf.constant(final_bias, dtype=tf.float32)
    predicted_class = int(np.argmax(scores))
    layer_name = target["name"] if target["inside"] is None else target["inside"] + "/" + target["name"]

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(batch, training=False)
        tape.watch(conv_outputs)
        features = conv_outputs
        for layer in tail_layers:
            features = layer(features, training=False)
        if features.shape[-1] != final_weights.shape[0]:
            raise ValueError("Feature size does not match the final Dense layer.")
        # Rebuild pre-softmax logits from the final Dense layer weights and bias.
        logits = tf.matmul(features, kernel) + bias
        probabilities = tf.nn.softmax(logits)
        class_logit = logits[0, predicted_class]

    if not np.allclose(probabilities.numpy()[0], scores, rtol=1e-5, atol=1e-6):
        raise ValueError("Grad-CAM logits do not reproduce the original prediction.")

    gradients = tape.gradient(class_logit, conv_outputs)
    resolution = f"{conv_outputs.shape[1]} x {conv_outputs.shape[2]}"
    base = {"layer": layer_name, "resolution": resolution}
    if gradients is None:
        return {**base, "status": "disconnected_gradients"}
    if not np.isfinite(gradients.numpy()).all():
        return {**base, "status": "non_finite_gradients"}

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    if not bool(tf.reduce_all(tf.math.is_finite(heatmap)).numpy()):
        return {**base, "status": "non_finite_heatmap"}

    max_activation = float(tf.reduce_max(heatmap))
    if max_activation <= 0:
        return {**base, "status": "no_positive_activation"}

    heatmap = heatmap / max_activation
    if not bool(tf.reduce_all(tf.math.is_finite(heatmap)).numpy()):
        return {**base, "status": "non_finite_heatmap"}
    return {**base, "status": "ok", "heatmap": heatmap.numpy()}


def gradcam(model, model_id, batch, scores):
    """Try the final feature map first, then the preceding convolution layer."""
    targets = gradcam_targets(model, model_id)
    tried = []
    for index, target in enumerate(targets):
        result = run_gradcam_target(model, batch, scores, target)
        if result["status"] == "ok":
            result["fallback_used"] = index > 0
            return result
        if result["status"] == "no_positive_activation":
            tried.append(f"{result['layer']} ({result['resolution']})")
            continue
        # Do not hide gradient or heatmap errors behind a fallback.
        return result
    return {"status": "no_positive_activation", "tried": tried}


def gradcam_message(result):
    status = result["status"]
    layer = result.get("layer", "")
    resolution = result.get("resolution", "")
    where = f"{layer} ({resolution})" if layer else "the selected layer"
    if status == "disconnected_gradients":
        return "error", f"Grad-CAM failed: gradients are disconnected from {where}."
    if status == "non_finite_gradients":
        return "error", f"Grad-CAM failed: gradients contain non-finite values at {where}."
    if status == "non_finite_heatmap":
        return "error", f"Grad-CAM failed: the heatmap contains non-finite values at {where}."
    if status == "no_positive_activation":
        tried = result.get("tried", [])
        if tried:
            return "warning", "No positive Grad-CAM activation was found at " + " or ".join(tried) + "."
        return "warning", f"No positive Grad-CAM activation was found at {where}."
    return "error", "Grad-CAM did not produce a valid explanation."


def overlay(small, heat):
    # Use more color where the predicted class has stronger positive support.
    base = small.resize((320, 320), Image.Resampling.BILINEAR)
    strength = np.asarray(
        Image.fromarray(heat.astype("float32")).resize(base.size, Image.Resampling.BILINEAR),
        dtype="float32",
    )
    strength = np.clip(strength, 0.0, 1.0)
    colors = np.zeros((320, 320, 3), dtype="uint8")
    colors[:, :, 0] = 255
    colors[:, :, 1] = (220 * (1 - strength)).astype("uint8")
    colors[:, :, 2] = 40
    opacity = Image.fromarray((180 * strength).astype("uint8"))
    return Image.composite(Image.fromarray(colors), base, opacity)


def header():
    art = quote('''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 180" preserveAspectRatio="xMaxYMax slice" aria-hidden="true">
        <circle cx="323" cy="76" r="97" fill="#153743"/>
        <path d="M62 180L217 88L261 116L371 51L480 118V180Z" fill="#1a4951"/>
        <path d="M90 180L275 111L333 134L440 87V180Z" fill="#216161"/>
        <path d="M135 180L287 119H301L409 180Z" fill="#0c1d29"/>
        <path d="M154 180L289 119M392 180L300 119" stroke="#7ce3cc" stroke-width="3"/>
        <path d="M271 180L294 119" stroke="#fff" stroke-width="4" stroke-dasharray="16 11 8 6 4 4"/>
        <path d="M344 65V172" stroke="#abc6ca" stroke-width="7"/>
        <circle cx="344" cy="68" r="49" fill="#f7fcfb"/>
        <circle cx="344" cy="68" r="44" fill="#0965c6"/>
        <path d="M324 48L362 86M335 86H362V59" fill="none" stroke="white" stroke-width="11"/>
      </svg>''')
    st.html("""
    <style>
      .block-container {max-width:1120px; padding-top:3.8rem; padding-bottom:2rem}
      .road {position:relative; overflow:hidden; background:#0e2430; padding:29px 32px;
             border-radius:18px; margin-bottom:4px; color:white}
      .road img {position:absolute;right:0;bottom:0;height:100%;width:43%}
      .road .copy {position:relative;width:70%}
      .road .tag {font-size:12px;letter-spacing:2px;color:#80e3ce;font-weight:700}
      .road .main {font-size:clamp(26px,3.2vw,40px);letter-spacing:-1.5px;
                   line-height:1.16;font-weight:730;margin:8px 0}
      .road .sub {font-size:15px;line-height:1.5;color:#d7e4e9}
      .eyebrow {font-size:12px;font-weight:700;letter-spacing:1.5px;color:#168b7d}
      .answer {font-size:clamp(23px,2.6vw,32px);font-weight:700;line-height:1.16;
               letter-spacing:-.8px;margin:7px 0 1px}
      .score {display:flex;align-items:baseline;justify-content:space-between;
              font-size:15px;gap:12px;margin-bottom:6px}
      .score b {font-variant-numeric:tabular-nums;white-space:nowrap}
      .track {background:rgba(128,147,158,.18);height:8px;border-radius:6px;overflow:hidden}
      .track div {height:100%;border-radius:6px}
      [data-testid="stTabs"] [role="tablist"] {gap:1.6rem}
      [data-testid="stTabs"] [role="tab"] {height:3rem}
      [data-testid="stTabs"] [role="tab"] p {font-size:15px;font-weight:600}
      [data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px}
      @media(max-width:760px){
        .road {padding:22px 18px} .road .copy {width:100%}
        .road img {display:none} .road .main {letter-spacing:-.8px}
        [data-testid="stTabs"] [role="tablist"] {gap:1rem}
      }
    </style>
    <div class="road">
      <img src="data:image/svg+xml,{art}" alt="">
      <div class="copy"><div class="tag">GTSRB &nbsp; / &nbsp; COMPUTER VISION</div>
      <div class="main">Traffic Sign Recognition</div>
      <div class="sub">Identify a German traffic sign and explore how the model made its prediction.</div></div>
    </div>
    """.replace("{art}", art))


def show_scores(scores, elapsed, model_id):
    spec = MODEL_SPECS[model_id]
    top = np.argsort(-scores, kind="stable")[:3]
    best = int(top[0])
    confidence = 100 * float(scores[best])
    st.caption(f"Selected model: {spec['experiment']} · {spec['architecture']}")
    st.html(f'<div class="eyebrow">PREDICTED SIGN</div><div class="answer">{CLASS_NAMES[best]}</div>')
    st.caption(
        f"Confidence: {confidence:.2f}% · Class {best} · "
        f"Inference time: {elapsed:.1f} ms · {spec['architecture']}"
    )
    st.divider()
    st.markdown("**Top three predictions**")
    for rank, index in enumerate(top):
        percent = 100 * float(scores[index])
        label = f"{percent:.2f}%" if percent >= 0.01 else "&lt;0.01%"
        color = "#139681" if rank == 0 else "#8198b3"
        st.html(f"""
        <div class="score"><span>{CLASS_NAMES[index]}</span><b>{label}</b></div>
        <div class="track"><div style="width:{percent}%;background:{color}"></div></div>
        """)
    st.caption("Scores are model probabilities. Even a high score can be wrong.")
    with st.expander("All 43 class scores"):
        table = pd.DataFrame({"Sign": CLASS_NAMES, "Score (%)": np.round(scores * 100, 2)})
        table = table.sort_values("Score (%)", ascending=False)
        st.dataframe(
            table,
            column_config={"Score (%)": st.column_config.NumberColumn(format="%.2f")},
            hide_index=True,
            height=280,
        )


def sample_paths():
    paths = {}
    for name, filename in SAMPLES.items():
        path = SAMPLE_DIR / filename
        if not path.is_file():
            path = TEST / filename
        if path.is_file():
            paths[name] = path
    return paths


def show_classifier():
    available = available_model_ids()
    if not available:
        st.error("No model files found. Add models/best_model.keras or models/model_e7.keras.")
        return None

    missing = [model_id for model_id in MODEL_ORDER if model_id not in available]
    left, right = st.columns([1, 1.08], gap="medium")

    with left, st.container(border=True):
        st.subheader("Sign image")
        st.caption("Upload one cropped traffic sign from the 43 supported classes. Keep the full sign border visible.")
        for model_id in missing:
            relative_path = MODEL_SPECS[model_id]["path"].relative_to(ROOT).as_posix()
            st.warning(f"{model_id} model file is missing: {relative_path}. The available model still works.")

        default_index = available.index("E8") if "E8" in available else 0
        model_id = st.selectbox(
            "Model",
            available,
            index=default_index,
            format_func=lambda key: f"{key} - {MODEL_SPECS[key]['architecture']}",
            key="model_choice",
        )
        spec = MODEL_SPECS[model_id]
        st.caption(
            f"Validation results: accuracy {spec['validation_accuracy']:.2f}% · "
            f"macro F1 {spec['validation_macro_f1']:.2f}%"
        )

        upload = st.file_uploader(
            "Upload a sign",
            type=["jpg", "jpeg", "png", "webp", "ppm"],
            label_visibility="collapsed",
            max_upload_size=10,
            key="sign_upload",
        )
        samples = sample_paths()
        source = None
        if upload is not None:
            source = upload
        elif samples:
            choice = st.selectbox("Or try a test image", list(samples), key="sample_choice")
            source = samples[choice]

        if source is not None:
            try:
                original, small, batch = prepare_image(source)
            except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
                st.error("Cannot read this image. Try a smaller JPG or PNG crop.")
                source = None
            else:
                a, b = st.columns(2)
                a.image(original, caption=f"Original · {original.width} × {original.height}", width="stretch")
                b.image(small, caption="Model input · 64 × 64", width="stretch")

    with right, st.container(border=True):
        if not spec["path"].is_file():
            st.warning(f"{model_id} model file is missing. Choose another available model.")
            return None
        if source is None:
            st.subheader("Prediction")
            st.info("Choose one image to see the three highest scores.")
            st.caption("This classifier recognizes 43 sign types. It cannot detect signs in a full street scene.")
            return None
        try:
            check_config(model_id)
            model = load_model(model_id, str(spec["path"]), spec["path"].stat().st_mtime_ns)
            scores, elapsed = predict(model, batch)
        except ImportError as error:
            st.error(f"Check the TensorFlow installation. {error}")
            return None
        except Exception as error:
            st.error(f"Could not load the {model_id} model or classify this image.")
            st.text(str(error)[:350])
            return None
        show_scores(scores, elapsed, model_id)
    return model_id, model, batch, small, scores


def show_explanation(result):
    if result is None:
        st.info("Make a prediction in the Recognize tab first.")
        return
    model_id, model, batch, small, scores = result
    spec = MODEL_SPECS[model_id]
    predicted_class = int(np.argmax(scores))
    st.subheader(CLASS_NAMES[predicted_class])
    st.caption(
        f"Selected model: {spec['experiment']} · {spec['architecture']} · "
        "Grad-CAM uses the predicted-class score before softmax."
    )
    try:
        outcome = gradcam(model, model_id, batch, scores)
    except Exception as error:
        st.error(f"Grad-CAM error: {str(error)[:250]}")
        return

    if outcome["status"] != "ok":
        kind, message = gradcam_message(outcome)
        if kind == "error":
            st.error(message)
        else:
            st.warning(message)
        return

    st.caption(f"Grad-CAM layer: {outcome['layer']} · Resolution: {outcome['resolution']}")
    a, b, note = st.columns([1, 1, 1.25], gap="medium")
    a.image(small, caption="Model input", width="stretch")
    b.image(overlay(small, outcome["heatmap"]), caption="Grad-CAM overlay", width="stretch")
    with note:
        st.markdown("**Reading the heatmap**")
        if outcome.get("fallback_used"):
            st.write(
                f"The final convolutional layer had no positive activation. "
                f"I used the preceding layer: {outcome['layer']} ({outcome['resolution']})."
            )
        st.write("Warm areas show positive support for the predicted class. Red marks the strongest response in this image.")
        st.write("The map is coarse and cannot locate fine details or prove why the model made a mistake.")


# Fixed measurements from the final E8 notebook. Live predictions use only the model files.
def show_experiments():
    st.subheader("Nine training experiments")
    st.caption("Final notebook run · 7,829 validation images · Ranked by macro F1")
    rows = [
        ("E8", "Augmentation, batch 32", 99.07, 98.47, 156.5),
        ("E4", "Augmentation, batch 64", 99.18, 98.44, 112.7),
        ("E2", "Improved CNN", 98.66, 97.44, 103.5),
        ("E9", "Augmentation, ELU", 98.42, 97.07, 88.5),
        ("E3", "Learning rate 0.0003", 97.64, 96.09, 103.7),
        ("E5", "Class weights", 97.32, 96.03, 79.2),
        ("E7", "MobileNetV2, fine-tuned", 96.60, 95.92, 219.5),
        ("E1", "Basic CNN", 93.31, 90.71, 43.4),
        ("E6", "MobileNetV2, frozen", 52.04, 44.77, 64.0),
    ]
    table = pd.DataFrame(rows, columns=["ID", "Experiment", "Accuracy (%)", "Macro F1", "Time (s)"])
    bar = st.column_config.ProgressColumn("Macro F1 (%)", min_value=0, max_value=100, format="%.2f")
    st.dataframe(table, column_config={"Macro F1": bar}, hide_index=True, width="stretch")
    st.write("E8 led E4 by 0.03 percentage points in macro F1. E4 had slightly higher accuracy. "
             "I selected E8 because macro F1 gives each class equal weight.")
    path = RESULTS / "training_histories.json"
    if path.exists():
        try:
            logs = json.loads(path.read_text(encoding="utf-8"))
            name = st.selectbox("Training curves", sorted(logs), index=next(
                i for i, n in enumerate(sorted(logs)) if n.startswith("E8 ")))
            frame = pd.DataFrame(logs[name])
            frame.index = pd.RangeIndex(1, len(frame) + 1, name="Epoch")
            a, b = st.columns(2)
            for column, metric in [(a, "accuracy"), (b, "loss")]:
                column.markdown(f"**{metric.title()}**")
                chart = frame[[metric, "val_" + metric]].copy()
                chart.columns = ["Training", "Validation"]
                column.line_chart(chart, color=["#0b9885", "#4778d6"], height=240)
        except (OSError, ValueError, KeyError, TypeError, StopIteration):
            st.caption("The local training history does not match the nine-experiment run.")


def show_dataset():
    st.subheader("German Traffic Sign Recognition Benchmark")
    a, b, c = st.columns(3)
    a.metric("Training images", "31,380")
    b.metric("Validation images", "7,829")
    c.metric("Test images", "12,630")
    st.write("I kept images of each physical sign together when I split the training data. "
             "All 43 classes appear in both training and validation.")
    st.markdown("**Images per class before the validation split**")
    counts = [210,2220,2250,1410,1980,1860,420,1440,1410,1470,2010,1320,2100,2160,780,
              630,420,1110,1200,210,360,330,390,510,270,1500,600,240,540,270,450,780,
              240,689,420,1200,390,210,2070,300,360,240,240]
    frame = pd.DataFrame({"Class ID": range(43), "Images": counts, "Sign": CLASS_NAMES})
    st.bar_chart(frame, x="Class ID", y="Images", color="#139681", height=260)
    st.caption("The largest class has 2,250 images. The smallest classes have 210 each.")
    with st.expander("Class names and sample counts"):
        st.dataframe(frame, hide_index=True, width="stretch")
    st.markdown(
        "- [Original ERDA GTSRB archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/)\n"
        "- [GTSRB dataset and citation](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)"
    )


def show_overview():
    st.subheader("Official test results — E8 (selected model)")
    st.caption("Official test results are reported for E8 only. No E7 test metrics are reported.")
    a, b, c = st.columns(3)
    a.metric("Test accuracy (E8)", "97.92%")
    b.metric("Test macro F1 (E8)", "96.10%")
    c.metric("Incorrect predictions (E8)", "263")
    st.write("E8 correctly classified 12,367 images. Removing eight exact duplicates "
             "shared with the training set left accuracy and macro F1 unchanged to two decimal places.")

    st.markdown("**Validation results for the two deployed models**")
    rows = []
    for model_id in MODEL_ORDER:
        spec = MODEL_SPECS[model_id]
        rows.append({
            "Model": model_id,
            "Architecture": spec["architecture"],
            "Validation accuracy (%)": spec["validation_accuracy"],
            "Validation macro F1 (%)": spec["validation_macro_f1"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("E7 validation results come from the final notebook. E7 test metrics are not reported.")

    st.markdown("**Where E8 struggled**")
    st.write("E8 recognized 30 of 60 pedestrian signs. It classified 17 as right-of-way and 13 as double curve. "
             "Every pedestrian prediction was correct, but the model missed half of the actual pedestrian signs.")
    st.write("The two most common errors were bumpy road classified as road work and 60 km/h classified as 80 km/h. Each occurred 27 times.")
    st.markdown("**What the models see**")
    st.write("Both models receive cropped German signs resized to 64 × 64 RGB pixels and divided by 255. "
             "E7 contains an internal Rescaling layer that converts its input to [-1, 1]. "
             "Each model chooses one of the 43 known classes, even for unrelated images.")
    st.write("Strong GTSRB scores do not guarantee the same performance on external images.")


if __name__ == "__main__":
    header()
    recognize, explain, experiments, dataset, overview = st.tabs(
        ["Recognize", "Grad-CAM", "Experiments", "Dataset", "Test results"]
    )
    with recognize:
        result = show_classifier()
    with explain:
        show_explanation(result)
    with experiments:
        show_experiments()
    with dataset:
        show_dataset()
    with overview:
        show_overview()
    st.divider()
    st.caption("Educational demo only. The model expects a single cropped sign. Do not use it for driving decisions.")
