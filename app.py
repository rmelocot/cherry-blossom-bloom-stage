from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import torch.nn.functional as F

app = Flask(__name__)
CORS(app)

class_names = [
    'florets_extend',
    'florets_visible',
    'fluffy_white',
    'green_bud',
    'peak_bloom',
    'peduncles_extend'
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=False)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, len(class_names))
)

model.load_state_dict(torch.load("blossom_stage_model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict_image(image):
    image = image.convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)

    return class_names[pred.item()], float(confidence.item())

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]
    image = Image.open(file)

    prediction, confidence = predict_image(image)

    return jsonify({
        "prediction": prediction,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)