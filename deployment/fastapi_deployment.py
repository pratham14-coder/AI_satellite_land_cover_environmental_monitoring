import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch
from torchvision.models import EfficientNet_B0_Weights
from src.model import get_model

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = r"F:\AI_satellite_land_cover_environmental_monitoring\Saved_model\best_model.pth"
NUM_CLASSES = 4
CLASS_NAMES = ["cloudy", "desert", "green_area", "water"]

# =========================
# IMAGE TRANSFORM (MATCHES IMAGENET TRAINING)
# =========================
weights = EfficientNet_B0_Weights.DEFAULT
transform = weights.transforms()

# =========================
# LOAD MODEL (NO ARCH CHANGE)
# =========================
model = get_model(NUM_CLASSES)

# SAFE LOAD — DOES NOT CHANGE MODEL
state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)
model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

# =========================
# FASTAPI APP
# =========================
app = FastAPI(
    title="Satellite Land Cover Prediction API",
    description="Upload a satellite image to predict land cover class."
)

@app.get("/")
async def home():
    return {"message": "API running. Use /predict"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        img_tensor = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred_idx].item()

        return JSONResponse({
            "predicted_class": CLASS_NAMES[pred_idx],
            "confidence": round(confidence, 4)
        })

    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )
