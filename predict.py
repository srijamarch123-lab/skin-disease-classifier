import torch
from torchvision import transforms, models
from PIL import Image
import sys
import torch.nn as nn
import pandas as pd

df = pd.read_csv('data/HAM10000_metadata.csv')
label_map = {v: i for i, v in enumerate(df['dx'].unique())}
idx_to_label = {v: k for k, v in label_map.items()}

def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 7)
    model.load_state_dict(torch.load('skin_model.pth', map_location='cpu'))
    model.eval()
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(img_path):
    print(f"Loading model...")
    model = load_model()
    print(f"Model loaded! Analyzing image...")
    
    image = Image.open(img_path).convert('RGB')
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top3 = torch.topk(probs, 3)

    print(f"\n Prediction for: {img_path}")
    print("-" * 40)
    for i in range(3):
        idx = top3.indices[i].item()
        prob = top3.values[i].item() * 100
        print(f"#{i+1}: {idx_to_label[idx]} — {prob:.1f}%")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
    else:
        predict(sys.argv[1])