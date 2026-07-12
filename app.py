import os
import json
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
import streamlit as st

# Setup page layout
st.set_page_config(
    page_title="Plant Leaf Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- Configuration & Paths -----------------
WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(WORKING_DIR, "models")
CLASS_INDICES_PATH = os.path.join(MODEL_DIR, "class_indices.json")
CUSTOM_CNN_WEIGHTS = os.path.join(MODEL_DIR, "custom_cnn_best.pth")
RESNET_WEIGHTS = os.path.join(MODEL_DIR, "resnet18_best.pth")

# Image preprocessing parameters
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Custom CSS for premium styling
st.markdown("""
<style>
    .main {
        background-color: #f7f9fa;
    }
    .stButton>button {
        background-color: #2e7d32;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
        box-shadow: 0 4px 12px rgba(46, 125, 50, 0.2);
    }
    .css-1py2c0c {
        border-radius: 12px;
        background-color: white;
        padding: 2rem;
        box-shadow: 0 4px 16px rgba(0,0,0,0.05);
    }
    h1 {
        color: #1b5e20;
        font-weight: 800;
        margin-bottom: 1.5rem;
    }
    h3 {
        color: #2e7d32;
        font-weight: 600;
    }
    .prediction-card {
        background-color: #e8f5e9;
        border-left: 6px solid #2e7d32;
        padding: 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Helpers & Model Implementations -----------------
# 1. Custom CNN class definition (must match training definition)
class PlantDiseaseCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.classifier(x)
        return x

@st.cache_resource
def load_class_indices():
    if not os.path.exists(CLASS_INDICES_PATH):
        # Fallback default indices if not trained yet
        return {str(i): f"Mock Class {i}" for i in range(15)}
    with open(CLASS_INDICES_PATH, 'r') as f:
        return json.load(f)

@st.cache_resource
def get_pytorch_transforms():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

@st.cache_resource
def load_custom_cnn_model(num_classes):
    model = PlantDiseaseCNN(num_classes=num_classes)
    if os.path.exists(CUSTOM_CNN_WEIGHTS):
        model.load_state_dict(torch.load(CUSTOM_CNN_WEIGHTS, map_location=torch.device('cpu')))
    model.eval()
    return model

# 2. Fastai-compatible ResNet-18 model architecture
class AdaptiveConcatPool2d(nn.Module):
    def __init__(self, sz=None):
        super().__init__()
        sz = sz or 1
        self.ap = nn.AdaptiveAvgPool2d(sz)
        self.mp = nn.AdaptiveMaxPool2d(sz)
    def forward(self, x): 
        return torch.cat([self.ap(x), self.mp(x)], 1)

class FastaiResNet18(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        from torchvision import models
        base = models.resnet18()
        self.body = nn.Sequential(*list(base.children())[:-2])
        self.head = nn.Sequential(
            AdaptiveConcatPool2d(),
            nn.Flatten(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.25),
            nn.Linear(1024, 512, bias=False),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes, bias=False)
        )
        
    def forward(self, x):
        x = self.body(x)
        x = self.head(x)
        return x

@st.cache_resource
def load_resnet_model(num_classes):
    model = FastaiResNet18(num_classes=num_classes)
    if os.path.exists(RESNET_WEIGHTS):
        state_dict = torch.load(RESNET_WEIGHTS, map_location=torch.device('cpu'))
        # Map fastai sequential key prefixes ("0." -> "body.", "1." -> "head.")
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('0.'):
                new_state_dict['body.' + k[2:]] = v
            elif k.startswith('1.'):
                new_state_dict['head.' + k[2:]] = v
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
    model.eval()
    return model

# ----------------- UI / App Flow -----------------
st.title("🌿 Plant Leaf Disease Classifier")
st.markdown("Replicated deep learning pipeline to identify diseases in Tomato, Potato, and Capsicum leaves.")

# Sidebar Configuration
st.sidebar.image("https://img.icons8.com/color/96/000000/sprout.png", width=96)
st.sidebar.header("Configuration")
model_option = st.sidebar.selectbox(
    "Choose Model Architecture",
    ("ResNet-18 (★ Primary / fastai)", "Custom CNN (Secondary / PyTorch)")
)

# Load class index mappings
class_indices = load_class_indices()
class_names = [class_indices[str(i)] for i in range(len(class_indices))]
num_classes = len(class_indices)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Loaded Classes ({num_classes}):**")
for idx, name in sorted(class_indices.items(), key=lambda x: int(x[0])):
    st.sidebar.text(f"• {name}")

# Core Interface
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Upload Leaf Image")
    uploaded_file = st.file_uploader(
        "Upload leaf photo (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"]
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

with col2:
    st.subheader("2. Disease Diagnosis")
    if uploaded_file is None:
        st.info("Please upload a leaf image on the left panel to begin classification.")
    else:
        classify_button = st.button("Run Model Diagnosis")
        
        if classify_button:
            with st.spinner("Analyzing image..."):
                # Preprocess for custom PyTorch transforms
                transform = get_pytorch_transforms()
                
                prediction = None
                confidence = 0.0
                
                # --- Model Option A: ResNet-18 (★ Primary) ---
                if "ResNet-18" in model_option:
                    model = load_resnet_model(num_classes)
                    if model is not None:
                        img_tensor = transform(image.convert('RGB')).unsqueeze(0)
                        with torch.no_grad():
                            outputs = model(img_tensor)
                            probabilities = torch.softmax(outputs, dim=1)
                            conf, pred_idx = torch.max(probabilities, 1)
                        prediction = class_names[pred_idx.item()]
                        confidence = conf.item()
                    else:
                        st.warning("ResNet-18 model weights not found. Training notebook must be run first to save models/resnet18_best.pth.")
                        
                # --- Model Option B: Custom CNN (PyTorch) ---
                else:
                    model = load_custom_cnn_model(num_classes)
                    if model is not None:
                        img_tensor = transform(image.convert('RGB')).unsqueeze(0)
                        with torch.no_grad():
                            outputs = model(img_tensor)
                            probabilities = torch.softmax(outputs, dim=1)
                            conf, pred_idx = torch.max(probabilities, 1)
                        prediction = class_names[pred_idx.item()]
                        confidence = conf.item()
                    else:
                        st.warning("Custom CNN model weights not found. Training notebook must be run first to save models/custom_cnn_best.pth.")
                
                if prediction is not None:
                    # Output Prediction Cards
                    is_healthy = "healthy" in prediction.lower()
                    
                    if is_healthy:
                        status_color = "green"
                        status_text = "HEALTHY"
                    else:
                        status_color = "red"
                        status_text = "DISEASED"
                        
                    st.markdown(f"""
                    <div class="prediction-card">
                        <h3>Diagnosis: <span style="color:{status_color}; font-weight:bold;">{status_text}</span></h3>
                        <p style="font-size:1.2rem; margin-top:0.5rem;">
                            Detected: <b>{prediction.replace('___', ' - ')}</b>
                        </p>
                        <p style="font-size:1.1rem;">
                            Confidence Score: <b>{confidence*100:.2f}%</b>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display progress bar for confidence
                    st.progress(confidence)
                    
                    # Display simple recommendations
                    st.markdown("### Suggested Action Steps:")
                    if is_healthy:
                        st.write("✓ Keep maintaining standard watering and fertilization schedules.")
                        st.write("✓ Perform periodic visual checkups on the lower stems.")
                    else:
                        st.write("⚠️ Isolate the infected plant if possible to avoid spread.")
                        st.write("⚠️ Remove infected leaves using sterilized pruning tools.")
                        st.write("⚠️ Consult standard agricultural treatments matching the specific pathogen.")
