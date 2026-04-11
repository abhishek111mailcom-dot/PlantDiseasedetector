import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_model():
    with open(os.path.join(BASE_DIR, "models", "class_names.json")) as f:
        class_names = json.load(f)
    model = models.efficientnet_b4(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(model.classifier[1].in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, len(class_names))
    )
    model.load_state_dict(torch.load(
        os.path.join(BASE_DIR, "models", "final_best.pth"),
        map_location="cpu"
    ))
    model.eval()
    return model, class_names

model, class_names = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(image):
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        top3 = torch.topk(probs, 3)
    results = {}
    for i in range(3):
        idx = top3.indices[0][i].item()
        prob = top3.values[0][i].item()
        label = class_names[idx].replace("___", " - ").replace("_", " ")
        results[label] = float(prob)
    return results

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="🌿 Plant Disease Detector",
    description="Upload a leaf image to detect plant diseases. Model: EfficientNetB4 | Accuracy: 99.28% | 38 classes"
).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))