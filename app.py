import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn
import pandas as pd

# Page config
st.set_page_config(
    page_title="Skin Disease Classifier",
    page_icon="🔬",
    layout="centered"
)

# Load label map from CSV
@st.cache_data
def load_label_map():
    df = pd.read_csv('data/HAM10000_metadata.csv')
    label_map = {v: i for i, v in enumerate(df['dx'].unique())}
    return {v: k for k, v in label_map.items()}

# Full disease names
DISEASE_INFO = {
    'nv':    ('Melanocytic Nevi', 'Benign mole — usually harmless'),
    'mel':   ('Melanoma', '⚠️ Malignant — consult a doctor immediately'),
    'bkl':   ('Benign Keratosis', 'Non-cancerous skin growth'),
    'bcc':   ('Basal Cell Carcinoma', '⚠️ Common skin cancer — needs treatment'),
    'akiec': ('Actinic Keratoses', '⚠️ Precancerous — monitor closely'),
    'vasc':  ('Vascular Lesion', 'Blood vessel related — usually benign'),
    'df':    ('Dermatofibroma', 'Benign fibrous nodule — harmless')
}

# Load model
@st.cache_resource
def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model.load_state_dict(torch.load('skin_model.pth', map_location='cpu'))
    model.eval()
    return model

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- UI ---
st.title("🔬 Skin Disease Classifier")
st.markdown("Upload a skin lesion image and the AI will classify it into one of 7 categories.")
st.warning("⚠️ This is an AI tool for educational purposes only. Always consult a dermatologist.")

uploaded_file = st.file_uploader("Upload a skin image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)
    
    with col2:
        with st.spinner("Analyzing..."):
            idx_to_label = load_label_map()
            model = load_model()
            
            tensor = transform(image).unsqueeze(0)
            with torch.no_grad():
                outputs = model(tensor)
                probs = torch.softmax(outputs, dim=1)[0]
                top3 = torch.topk(probs, 3)
            
            st.subheader("Results")
            for i in range(3):
                idx = top3.indices[i].item()
                prob = top3.values[i].item()
                label = idx_to_label[idx]
                name, info = DISEASE_INFO[label]
                
                if i == 0:
                    st.success(f"**#{i+1}: {name}**")
                    st.markdown(f"*{info}*")
                    st.progress(prob, text=f"{prob*100:.1f}%")
                else:
                    st.markdown(f"**#{i+1}: {name}** — {prob*100:.1f}%")