import streamlit as st
import numpy as np
import cv2
from keras.models import load_model
from PIL import Image

# ✅ MUST be the first Streamlit command
st.set_page_config(page_title="🧠 Brain Tumor Classifier & Segmenter", layout="centered")

# 📌 Load models with caching
@st.cache_resource
def load_classification_model():
    return load_model(r"D:\Training\Computer Vision\Brain Tumor\Tumor.h5")

@st.cache_resource
def load_segmentation_model():
    return load_model(r"D:\Training\Computer Vision\Brain Tumor\brain_tumor_unet_model.h5")

classifier = load_classification_model()
segmenter = load_segmentation_model()

# 📌 App Title
st.title("🧠 Brain Tumor Classifier & Segmenter")
st.markdown(
    "Upload an **MRI brain scan** to either:\n"
    "- 🔍 **Classify** whether it has a tumor\n"
    "- ✂️ **Segment** the tumor region"
)

# 📌 Mode Selection
mode = st.radio("Select Task:", ["Classification", "Segmentation"])

# 📌 Upload image
uploaded_file = st.file_uploader("📤 Upload an MRI image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # 🖼️ Load & show uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # 📌 Convert to NumPy array
    img_array = np.array(image)

    if mode == "Classification":
        # 🔄 Preprocess for classification model
        resized = cv2.resize(img_array, (128, 128))
        normalized = resized / 255.0
        input_data = np.expand_dims(normalized, axis=0)

        prediction = classifier.predict(input_data)
        class_index = np.argmax(prediction)
        class_labels = ["No Tumor", "Tumor"]
        confidence = np.max(prediction)

        # ✅ Output classification result
        st.subheader("🧾 Prediction:")
        st.success(f"**{class_labels[class_index]}** (Confidence: {confidence:.2%})")

    elif mode == "Segmentation":
        # 🔄 Preprocess for segmentation model
        resized = cv2.resize(img_array, (128, 128))
        normalized = resized / 255.0
        input_data = np.expand_dims(normalized, axis=0)

        predicted_mask = segmenter.predict(input_data)[0]
        binary_mask = (predicted_mask > 0.5).astype(np.uint8) * 255
        binary_mask = binary_mask.squeeze()

        # Resize mask to original image dimensions
        binary_mask_resized = cv2.resize(binary_mask, (img_array.shape[1], img_array.shape[0]))

        # ✅ Output segmentation mask
        st.subheader("🧠 Tumor Segmentation Mask:")
        st.image(binary_mask_resized, caption='Predicted Tumor Region', use_column_width=True, clamp=True)