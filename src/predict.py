import torch
import torch_directml
from torchvision import transforms
from PIL import Image
from model import get_model
from datasets import train_datasets


# DEVICE
device = torch_directml.device()

# MODEL
num_classes = len(train_datasets.classes)
model = get_model(num_classes)
model.load_state_dict(torch.load(
    r"F:\AI_satellite_land_cover_environmental_monitoring\Saved_model",
    map_location=device
))
model.to(device)
model.eval()

# TRANSFORM
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        pred = torch.argmax(output, dim=1).item()

    return train_datasets.classes[pred]


# RUN
image_path = r"F:\AI_satellite_land_cover_environmental_monitoring\Final_Data_Prepare\test\desert\desert(30).jpg"  
result = predict(image_path)
print("Prediction:", result)
