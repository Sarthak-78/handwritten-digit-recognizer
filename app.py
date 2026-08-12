import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from PIL import Image
from model import CNNModel

import pickle
import torch
import torch.nn as nn
from torchvision import transforms

st.title("✍️ MNIST Digit Recognizer")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#==========================================================
#BUILDING UP THE MODEL
#==========================================================
@st.cache_resource
def load_params():
    with open('best_params.pkl', 'rb') as f:
        params = pickle.load(f)
    return params
params = load_params()

@st.cache_resource
def load_model():
    model = CNNModel(1).to(device=device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.eval()
    return model
model = load_model()
transformations = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.ToTensor()
])

#==========================================================
# MODEL INFO
#==========================================================

with st.sidebar:
    st.title("🔧 Model Details")
    st.markdown("---")
    st.subheader("Architecture")
    st.write(f"Input channels: 1")
    st.write(f"Conv 1 filters: {params['kernel1']}")
    st.write(f"Conv 2 filters: {params['kernel2']}")
    st.write(f"Hidden layer 1: {params['units1']}")
    st.write(f"Hidden layer 2: {params['units2']}")
    st.markdown("---")
    st.subheader("Model")
    st.write(f"Device: {device}")
    st.write("Input size: (1, 28, 28)")
    st.write("Output classes: 10")

#==========================================================
#IMAGE INPUT AND PREPROCESSING
#==========================================================
def get_image_box(image):
    image = np.array(image, dtype="uint8")
    height, width = image.shape
    upper_edge = 0
    for i in range(height):
        for j in range(width):
            if image[i, j]<250:
                upper_edge = i
                break
        if upper_edge > 0: break;

    lower_edge = height
    for i in range(height-1, -1, -1):
        for j in range(width):
            if image[i, j]<250:
                lower_edge = i
                break
        if lower_edge < height: break;

    right_edge = width
    for j in range(width-1, -1, -1):
        for i in range(height):
            if image[i, j]<250:
                right_edge = j
                break
        if right_edge < width:
            break

    left_edge = 0
    for j in range(width):
        for i in range(height):
            if image[i, j]<250:
                left_edge = j
                break
        if left_edge > 0: break;

    return upper_edge,lower_edge,left_edge,right_edge
def centered_img(img):
    img = np.array(img, dtype='uint8')

    upper_edge,lower_edge,left_edge,right_edge = get_image_box(img)
    img = img[upper_edge-1:lower_edge+2, left_edge-1:right_edge+2]

    return img
def pad_image(img):
    img = np.array(img, dtype='uint8')

    size = max(img.shape)
    height, width = img.shape

    pad_h = size-height
    pad_w = size-width

    img = np.pad(img, ((pad_h//2, pad_h-pad_h//2), (pad_w//2, pad_w-pad_w//2)), mode='constant', constant_values=255)
    return img
def preprocess(img):
    pil_image = Image.fromarray(img.astype('uint8')).convert('L')
    pil_image = centered_img(pil_image)
    pil_image = pad_image(pil_image)
    pil_image = 255 - pil_image
    pil_image = Image.fromarray(pil_image.astype('uint8')).resize(size=(20, 20), resample=Image.Resampling.LANCZOS)
    pil_image = np.array(pil_image, dtype='uint8')
    pil_image = np.pad(pil_image, ((4, 4), (4, 4)), mode='constant', constant_values=0)
    pil_image = Image.fromarray(pil_image)

    return pil_image

left, center, right = st.columns([1, 2, 1])
with center:
    st.markdown(
        '<div class="section-title">✏️ Draw a digit</div>',
        unsafe_allow_html=True,
    )
    canvas = st_canvas(
        fill_color="#000000",
        stroke_width=10,
        background_color="#ffffff",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas"
    )
    st.caption("Draw a single digit from 0 to 9")
image_data = canvas.image_data

#==========================================================
# PAGE INFO
#==========================================================

st.set_page_config(
    page_title="MNIST Digit Recognizer",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    /* ---------- Global ---------- */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1100px;
    }
    /* ---------- Header ---------- */
    .main-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }

    /* ---------- Section titles ---------- */

    .section-title {
        font-size: 1.25rem;
        font-weight: 650;
        margin-bottom: 0.8rem;
    }

    /* ---------- Cards ---------- */

    .card {
        padding: 1.4rem;
        border-radius: 16px;
        border: 1px solid rgba(128,128,128,0.25);
        background: rgba(128,128,128,0.05);
        margin-bottom: 1rem;
    }

    /* ---------- Prediction ---------- */

    .prediction-label {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    .prediction-digit {
        text-align: center;
        font-size: 5rem;
        font-weight: 750;
        line-height: 1;
        margin: 0.3rem 0;
    }

    .confidence {
        text-align: center;
        font-size: 1.15rem;
        margin-bottom: 1rem;
    }

    /* ---------- Divider ---------- */

    .soft-divider {
        margin: 1.5rem 0;
        border: none;
        border-top: 1px solid rgba(128,128,128,0.2);
    }

    /* ---------- Footer ---------- */

    .footer {
        text-align: center;
        color: #888;
        font-size: 0.85rem;
        margin-top: 2rem;
    }

</style>
""", unsafe_allow_html=True)

#==========================================================
# PREDICTION AND RESULT DISPLAY
#==========================================================
if image_data is not None:
    input_image = preprocess(image_data)

    with center:
        predict_button = st.button("Predict")
    if predict_button:
        with torch.no_grad():
            feature = transformations(np.array(input_image)).to(device=device).unsqueeze(0)
            logits = model(feature)
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            max_probability = probabilities[0, prediction].item()

        #============================================================
        # PREDICTION RESULTS
        #============================================================
        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="prediction-label">'
            'PREDICTED DIGIT'
            '</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<div class="prediction-digit">'
            f'{prediction}'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            f'<div class="confidence">'
            f'Confidence: <b>{max_probability:.2%}</b>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )
        # ============================================================
        # PROBABILITY DISTRIBUTION
        # ============================================================
        st.markdown(
            '<div class="section-title">'
            '📊 Prediction probabilities'
            '</div>',
            unsafe_allow_html=True
        )
        proba_df = pd.DataFrame({
            "Digits": range(10),
            "Probability": probabilities[0].cpu().numpy(),
        })
        st.bar_chart(proba_df, x="Digits", y="Probability", height=400)

        # ====================================================
        # MODEL INFO
        # ====================================================
        with st.sidebar:
            st.markdown("---")
            st.subheader("📦 Input Tensor")

            st.write(f"Shape: {tuple(feature.shape)}")
            st.write(f"Min: {feature.min().item():.4f}")
            st.write(f"Max: {feature.max().item():.4f}")
            st.write(f"Mean: {feature.mean().item():.4f}")
            st.image(
                feature.squeeze().cpu().numpy(),
                caption="Model input",
                clamp=True
            )

            #============================================================
            # PREPROCESSING INFORMATION
            #============================================================
            st.markdown('---')
            st.subheader("Preprocessing")
            st.write("Crop - Square - Invert")
            st.write("Resize: (20, 20)")
            st.write("Padding: 4 px")
            st.write("Final: (28, 28)")
            st.write("Pixel range: 0–1")

else:
    st.info(
        "👆 Draw a digit on the canvas to get started."
    )

#=====================================================
# FOOTER
#=====================================================

st.markdown(
    '<div class="footer">'
    'Built with PyTorch • Streamlit • MNIST CNN'
    '</div>',
    unsafe_allow_html=True
)