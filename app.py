import json
import time
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="wide")

MODEL_PATH = "models/plant_disease_model.keras"
CLASSES_PATH = "models/class_names.json"
IMG_SIZE = (224, 224)

# Actionable recommendations mapped by disease keywords
RECOMMENDATIONS = {
    "healthy": "Leaf looks healthy. Maintain regular watering, balanced fertilization, and weekly visual checks.",
    "Bacterial_spot": "Remove infected leaves immediately. Apply a copper-based bactericide and avoid overhead watering.",
    "Early_blight": "Prune lower affected leaves. Apply a fungicide containing chlorothalonil or mancozeb every 7–10 days.",
    "Late_blight": "Urgent: Remove and destroy infected plants to stop spread. Apply copper or chlorothalonil fungicide immediately.",
    "Leaf_Mold": "Improve air circulation and reduce humidity. Apply a targeted fungicide if infection spreads.",
    "Septoria_leaf_spot": "Remove spotted leaves and mulch around the base. Apply chlorothalonil or copper fungicide.",
    "Spider_mites": "Spray leaves (especially undersides) with neem oil or insecticidal soap. Increase humidity slightly.",
    "Target_Spot": "Remove heavily infected foliage. Apply a broad-spectrum fungicide (azoxystrobin or chlorothalonil).",
    "YellowLeaf__Curl_Virus": "Control whiteflies using yellow sticky traps or neem oil. Remove severely infected plants.",
    "mosaic_virus": "No chemical cure. Remove and destroy infected plants, and disinfect tools to prevent spread.",
}


def get_recommendation(class_name: str) -> str:
    for key, advice in RECOMMENDATIONS.items():
        if key.lower() in class_name.lower():
            return advice
    return "Isolate the affected plant, remove damaged leaves, and consult a local agricultural extension officer."


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


def make_gradcam_heatmap(img_array: np.ndarray, model: tf.keras.Model, pred_index: int) -> np.ndarray:
    # Locate the nested MobileNetV2 base model (skip data_augmentation)
    base_model = None
    base_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            base_model = layer
            base_idx = idx
            break

    if base_model is None:
        return np.zeros(IMG_SIZE)

    last_conv_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer("out_relu").output,
    )

    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_array.copy())

    with tf.GradientTape() as tape:
        conv_outputs = last_conv_model(preprocessed, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in model.layers[base_idx + 1 :]:
            x = layer(x, training=False)
        class_channel = x[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(original_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    img_resized = original_img.resize(IMG_SIZE)
    img_np = np.array(img_resized, dtype=np.float32)

    heatmap_uint8 = np.uint8(255 * heatmap)
    jet = plt.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3] * 255
    jet_heatmap = jet_colors[heatmap_uint8]

    jet_img = Image.fromarray(np.uint8(jet_heatmap)).resize(IMG_SIZE)
    superimposed = np.clip(np.array(jet_img) * alpha + img_np * (1 - alpha), 0, 255)
    return Image.fromarray(np.uint8(superimposed))


# --- UI ---
st.title("🌿 Automated Plant Disease Detection")
st.caption("Upload a leaf image for real-time deep learning diagnosis, Grad-CAM explainability, and treatment advice.")

try:
    model, class_names = load_artifacts()
except Exception as e:
    st.error(
        f"Could not load model or class names. Make sure `models/plant_disease_model.keras` and `models/class_names.json` exist.\n\nDetails: {e}"
    )
    st.stop()

uploaded_file = st.file_uploader("Upload a leaf image (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_resized = image.resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    start_time = time.perf_counter()
    preds = model.predict(img_array, verbose=0)[0]
    latency_ms = (time.perf_counter() - start_time) * 1000

    pred_idx = int(np.argmax(preds))
    pred_class = class_names[pred_idx]
    confidence = float(preds[pred_idx]) * 100
    clean_name = pred_class.replace("___", " — ").replace("__", " — ").replace("_", " ")

    heatmap = make_gradcam_heatmap(img_array, model, pred_idx)
    gradcam_img = overlay_heatmap(image, heatmap)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Uploaded Leaf")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("Grad-CAM Attention Map")
        st.image(gradcam_img, use_container_width=True)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Detected Condition", clean_name)
    m2.metric("Confidence", f"{confidence:.2f}%")
    m3.metric("Inference Latency", f"{latency_ms:.0f} ms")

    advice = get_recommendation(pred_class)
    if "healthy" in pred_class.lower():
        st.success(f"**Status:** {clean_name}\n\n**Suggested Action:** {advice}")
    else:
        st.warning(f"**Detected:** {clean_name}\n\n**Suggested Action:** {advice}")

    with st.expander("Top 3 Predictions"):
        top3_idx = np.argsort(preds)[-3:][::-1]
        for idx in top3_idx:
            label = class_names[idx].replace("___", " — ").replace("_", " ")
            st.write(f"**{label}** — {preds[idx]*100:.2f}%")
            st.progress(float(preds[idx]))