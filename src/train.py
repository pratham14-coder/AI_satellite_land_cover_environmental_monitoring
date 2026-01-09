import torch
import torch.nn as nn
import torch_directml
import torch.optim as optim
from datasets import train_dataloader, val_dataloader, train_datasets
from model import get_model
from evaluate import model_evaluation


DEVICE = torch_directml.device()
LR = 3e-4
EPOCHS = 10
NUM_CLASSES = len(train_datasets.classes)

SAVE_PATH = r"F:\AI_satellite_land_cover_environmental_monitoring\Saved_model\best_model.pth"


model = get_model(NUM_CLASSES).to(DEVICE)


model.classifier[0] = nn.Dropout(p=0.3)

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", patience=3, factor=0.3
)


def training_per_epochs(loader):
    model.train()
    total_loss = 0.0
    correct, total = 0, 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


best_acc = 0.0

for epoch in range(EPOCHS):
    train_loss, train_acc = training_per_epochs(train_dataloader)
    val_loss, val_acc = model_evaluation(
        model, val_dataloader, criterion, DEVICE
    )

    scheduler.step(val_loss)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
    )

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
        print("✅ Saved Best Model")

    torch.cuda.empty_cache()
