import torch
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image

class_names = [
    'florets_extend',
    'florets_visible',
    'fluffy_white',
    'green_bud',
    'peak_bloom',
    'peduncles_extend'
]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.resnet18(pretrained=False)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, len(class_names))
)

model.load_state_dict(torch.load("blossom_stage_model.pth", map_location=device))
model = model.to(device)
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)

    return class_names[pred.item()]

# TEST IMAGE HERE
print(predict("test.jpg"))