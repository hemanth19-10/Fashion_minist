
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Fashion MNIST Classifier",
    page_icon="👕",
    layout="wide"
)

# --------------------------------
# 2. Class Names
# --------------------------------

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# --------------------------------
# 3. Theme Selection
# --------------------------------

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

theme = st.sidebar.radio(
    "🎨 Select Theme",
    ["Dark", "Light"],
    key="theme"
)

if theme == "Dark":
    bg = "#111827"
    card = "#1F2937"
    text = "#F9FAFB"
    muted = "#D1D5DB"
else:
    bg = "#F3F4F6"
    card = "#FFFFFF"
    text = "#111827"
    muted = "#4B5563"

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {bg};
        color: {text};
    }}

    [data-testid="stSidebar"] {{
        background-color: {card};
    }}

    .main-title {{
        font-size: 36px;
        font-weight: 800;
        color: {text};
        text-align: center;
        padding: 12px;
    }}

    .subtitle {{
        text-align: center;
        color: {muted};
        font-size: 16px;
        margin-bottom: 25px;
    }}

    .result-card {{
        background-color: {card};
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #64748b;
        margin-top: 12px;
    }}

    .result-label {{
        color: {muted};
        font-size: 14px;
    }}

    .result-value {{
        color: {text};
        font-size: 25px;
        font-weight: bold;
    }}

    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------
# 4. Load Model
# --------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("Fashion-mnist.keras")

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# --------------------------------
# 5. Header
# --------------------------------

st.markdown(
    '<div class="main-title">👕 Fashion MNIST Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Upload a fashion image and let our CNN model
        identify its category using Deep Learning.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# --------------------------------
# 6. Sidebar Information
# --------------------------------

st.sidebar.title("⚙️ Model Information")

st.sidebar.info(
    """
    **Model:** Convolutional Neural Network

    **Dataset:** Fashion MNIST

    **Image Size:** 28 × 28

    **Color:** Grayscale

    **Classes:** 10
    """
)

st.sidebar.markdown("---")
st.sidebar.caption("Built using Python, TensorFlow and Streamlit")

# --------------------------------
# 7. Image Upload
# --------------------------------

st.subheader("📤 Upload Your Fashion Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"],
    help="Upload a clothing or footwear image."
)

if uploaded_file is not None:

    try:
        original_image = Image.open(uploaded_file).convert("L")

        # Resize to Fashion MNIST dimensions
        processed_image = original_image.resize(
            (28, 28),
            Image.Resampling.LANCZOS
        )

        image_array = np.array(
            processed_image,
            dtype="float32"
        ) / 255.0

        # Add channel and batch dimensions
        image_array = np.expand_dims(image_array, axis=-1)
        image_array = np.expand_dims(image_array, axis=0)

        # --------------------------------
        # 8. Image Preview
        # --------------------------------

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🖼️ Original Image")
            st.image(
                original_image,
                width=280
            )

        with col2:
            st.markdown("### 🔍 Processed Image")
            st.image(
                processed_image,
                width=280,
                clamp=True
            )

        st.caption(
            f"Input shape: {image_array.shape} | "
            f"Pixel range: {image_array.min():.2f}–{image_array.max():.2f}"
        )

        st.divider()

        # --------------------------------
        # 9. Prediction
        # --------------------------------

        predict_col, reset_col = st.columns([3, 1])

        with predict_col:
            predict_button = st.button(
                "🚀 Predict Fashion Category",
                use_container_width=True,
                type="primary"
            )

        with reset_col:
            reset_button = st.button(
                "🔄 Reset",
                use_container_width=True
            )

        if reset_button:
            st.session_state.pop("prediction_result", None)
            st.rerun()

        if predict_button:

            with st.spinner("🧠 CNN model is analyzing the image..."):

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                predicted_class = int(np.argmax(predictions))
                confidence = float(predictions[predicted_class] * 100)

                st.session_state.prediction_result = {
                    "predictions": predictions,
                    "predicted_class": predicted_class,
                    "confidence": confidence
                }

        # --------------------------------
        # 10. Display Results
        # --------------------------------

        if "prediction_result" in st.session_state:

            result = st.session_state.prediction_result

            predictions = result["predictions"]
            predicted_class = result["predicted_class"]
            confidence = result["confidence"]

            st.divider()
            st.subheader("🎯 Prediction Result")

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:
                st.metric(
                    "Predicted Category",
                    class_names[predicted_class]
                )

            with result_col2:
                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

            with result_col3:
                st.metric(
                    "Total Classes",
                    len(class_names)
                )

            st.success(
                f"Prediction: {class_names[predicted_class]}"
            )

            # --------------------------------
            # 11. Top 3 Predictions
            # --------------------------------

            st.subheader("🏆 Top 3 Predictions")

            top_indices = np.argsort(predictions)[::-1][:3]

            for rank, index in enumerate(top_indices, start=1):

                probability = float(predictions[index] * 100)

                st.write(
                    f"**{rank}. {class_names[index]} — "
                    f"{probability:.2f}%**"
                )

                st.progress(
                    min(max(probability / 100, 0.0), 1.0)
                )

            # --------------------------------
            # 12. All Class Probabilities
            # --------------------------------

            st.divider()
            st.subheader("📊 Class Probability Analysis")

            probability_df = pd.DataFrame({
                "Fashion Category": class_names,
                "Probability (%)": predictions * 100
            }).sort_values(
                "Probability (%)",
                ascending=False
            )

            st.bar_chart(
                probability_df.set_index("Fashion Category")
            )

            with st.expander("📋 View Detailed Probability Table"):
                st.dataframe(
                    probability_df.reset_index(drop=True).style.format({
                        "Probability (%)": "{:.2f}%"
                    }),
                    use_container_width=True
                )

            # --------------------------------
            # 13. Download Prediction
            # --------------------------------

            csv_data = probability_df.to_csv(index=False)

            st.download_button(
                "⬇️ Download Prediction Report",
                data=csv_data,
                file_name="fashion_prediction.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.info(
                "The CNN model selects the class with the highest "
                "predicted score. Confidence is the model's output "
                "score, not a guarantee that the prediction is correct."
            )

    except Exception as e:
        st.error(f"Error processing image: {e}")

else:
    st.info("👆 Please upload a fashion image to start prediction.")

    st.markdown("### 👕 Supported Categories")

    category_cols = st.columns(5)

    for i, category in enumerate(class_names):
        with category_cols[i % 5]:
            st.markdown(f"**{category}**")
