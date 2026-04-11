
import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import json

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="Plant",
    layout="centered"
)

@st.cache_resource
def load_model():
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def build_model(num_classes):
        model = models.efficientnet_b4(weights=None)
        for param in model.parameters():
            param.requires_grad = False
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(model.classifier[1].in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes)
        )
        return model.to(device)
    
    with open("models/class_names.json") as f:
        class_names = json.load(f)
    
    model = build_model(len(class_names))
    model.load_state_dict(torch.load("models/final_best.pth", map_location=device))
    model.eval()
    return model, class_names, device

def predict(image, model, class_names, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs   = torch.softmax(outputs, dim=1)
        top3    = torch.topk(probs, 3)
    results = []
    for i in range(3):
        idx  = top3.indices[0][i].item()
        prob = top3.values[0][i].item() * 100
        results.append((class_names[idx], prob))
    return results

disease_info = {
    "blight":  {"severity": "HIGH",    "action": "Apply fungicide immediately. Remove infected leaves."},
    "rust":    {"severity": "MEDIUM",  "action": "Apply copper-based fungicide. Improve air circulation."},
    "scab":    {"severity": "MEDIUM",  "action": "Apply sulfur-based fungicide. Avoid overhead watering."},
    "mold":    {"severity": "MEDIUM",  "action": "Improve ventilation. Reduce humidity. Apply fungicide."},
    "spot":    {"severity": "LOW",     "action": "Remove affected leaves. Apply appropriate pesticide."},
    "healthy": {"severity": "NONE",    "action": "Plant is healthy! Continue regular care."},
    "virus":   {"severity": "HIGH",    "action": "No cure. Remove infected plants to prevent spread."},
    "mite":    {"severity": "MEDIUM",  "action": "Apply miticide. Increase humidity around plants."},
}

def get_info(class_name):
    name_lower = class_name.lower()
    for key, info in disease_info.items():
        if key in name_lower:
            return info
    return {"severity": "UNKNOWN", "action": "Consult an agricultural expert."}

st.title("Plant Disease Detector")
st.markdown("### AI-Powered Leaf Disease Detection")
st.markdown("Upload a leaf image to instantly detect plant diseases using Deep Learning")
st.divider()

model, class_names, device = load_model()
st.success(f"Model loaded! Running on: {str(device).upper()}")

uploaded = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Uploaded Leaf", use_column_width=True)
    
    with col2:
        with st.spinner("Analyzing leaf..."):
            results = predict(image, model, class_names, device)
        
        top_class, top_conf = results[0]
        parts   = top_class.split("___")
        plant   = parts[0].replace("_", " ") if len(parts) > 0 else top_class
        disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
        info    = get_info(top_class)
        
        st.success("Analysis Complete!")
        st.metric("Plant",      plant)
        st.metric("Condition",  disease)
        st.metric("Confidence", f"{top_conf:.1f}%")
        
        if info["severity"] == "NONE":
            st.success(f"Severity: {info['severity']}")
        elif info["severity"] in ["HIGH"]:
            st.error(f"Severity: {info['severity']}")
        else:
            st.warning(f"Severity: {info['severity']}")

    st.divider()
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Top 3 Predictions")
        for cls, conf in results:
            label = cls.replace("___", " - ").replace("_", " ")
            st.write(f"**{label}**")
            st.progress(conf / 100)
            st.caption(f"{conf:.2f}%")
    
    with col4:
        st.subheader("Recommended Action")
        st.info(info["action"])
        st.subheader("Model Info")
        st.write("**Architecture:** EfficientNetB4")
        st.write("**Accuracy:** 99.28%")
        st.write("**Classes:** 38 disease types")
        st.write("**Training:** 87,867 images")

st.divider()
st.caption("Plant Disease Detection AI | EfficientNetB4 | Accuracy: 99.28% | Section 3A Project")
