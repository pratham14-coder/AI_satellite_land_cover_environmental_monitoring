import torch
from torchvision.datasets import ImageFolder
from Data_Augmentation import train_transforms ,test_transfroms
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights

# Use EfficientNet default transforms (resize + normalize)
weights = EfficientNet_B0_Weights.DEFAULT
transform = weights.transforms()

TRAIN_DIR = r"F:\AI_satellite_land_cover_environmental_monitoring\Final_Data_Prepare\train"
TEST_DIR = r"F:\AI_satellite_land_cover_environmental_monitoring\Final_Data_Prepare\test"
VAL_DIR  = r"F:\AI_satellite_land_cover_environmental_monitoring\Final_Data_Prepare\val"


train_datasets = ImageFolder(root = TRAIN_DIR , transform=train_transforms)
test_datasets = ImageFolder(root = TEST_DIR ,transform=test_transfroms)
val_datasets = ImageFolder(root= VAL_DIR ,transform=test_transfroms)

train_dataloader = DataLoader(train_datasets ,batch_size=64,shuffle=True,num_workers=0,pin_memory=True)
test_dataloader = DataLoader(test_datasets ,batch_size=64,shuffle=False,num_workers=0,pin_memory=True)
val_dataloader = DataLoader(val_datasets ,batch_size=32,shuffle=False,num_workers=0,pin_memory=True)