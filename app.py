import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

CLASS_NAMES = ["Airplane", "Automobile", "Bird", "Cat", "Deer",
               "Dog", "Frog", "Horse", "Ship", "Truck"]
MODEL_PATH = "outputs/cnn_image_classifier.keras"

st.set_page_config(page_title="CNN Image Classifier", page_icon="🖼️")
st.title("CNN Feature Extractor & Image Classifier")
st.write("Upload an image to classify it into one of the 10 CIFAR-10 categories.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        resized = image.resize((32, 32))
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        probabilities = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
        index = int(np.argmax(probabilities))
        st.subheader(f"Predicted category: {CLASS_NAMES[index]}")
        st.write(f"Prediction confidence: {probabilities[index] * 100:.2f}%")
        st.caption("The model was trained on small 32×32 CIFAR-10 images. Results on unrelated real-world photos may be less reliable.")
        st.bar_chart({CLASS_NAMES[i]: float(probabilities[i]) for i in range(10)})
except Exception:
    st.warning("Trained model not found. First run: python train.py")
