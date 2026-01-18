import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
import os
import cv2
import numpy as np

#base config
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 30 #adjusted from 20
DATA_CSV = "dataset/labels.csv"
IMG_DIR = "dataset/images"

#draw data from csv + imgs
class RobotDataset(Dataset):
    def __init__(self, csv_file, img_dir):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir

        # transform resize to 64x64 + convert to tensor 0 or 1 floats
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((64, 64)), 
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        img_path = os.path.join(self.img_dir, row['filename'])
        image = cv2.imread(img_path)
        
        if image is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        labels = torch.tensor([row['x'], row['y'], row['z']], dtype=torch.float32)
        
        image_tensor = self.transform(image)
        
        return image_tensor, labels

# nn architecture: Conv2d -> ReLU -> MaxPool -> Linear
class SimpleVisNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        #filters / conv layers
        self.features = nn.Sequential(
            # Conv1: Input 3 channels -> Output 16 channels
            nn.Conv2d(3, 16, kernel_size=3, padding=1), 
            nn.ReLU(), 
            nn.MaxPool2d(2), # 64x64 -> 32x32
            
            # Conv2: 16 -> 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1), 
            nn.ReLU(), 
            nn.MaxPool2d(2), # 32x32 -> 16x16
            
            # Conv3: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1), 
            nn.ReLU(), 
            nn.MaxPool2d(2)  # 16x16 -> 8x8
        )
        
        # regressor -> fully connected layers
        # flatten size: 64 channels * 8 width * 8 height = 4096
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 3) # Output as X, Y, Z
        )

    def forward(self, x):
        x = self.features(x)
        return self.regressor(x)

# main training loop
if __name__ == "__main__":
    # Mac optimization -> MPS and CUDA if available, default CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("MAC GPU (MPS) accelerated")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA GPU accelerated")
    else:
        device = torch.device("cpu")
        print("Default to CPU")

    dataset = RobotDataset(DATA_CSV, IMG_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # init model
    model = SimpleVisNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss() # MSE for regression

    print(f"Starting training for {EPOCHS} epochs...")

    for epoch in range(EPOCHS):
        total_loss = 0
        
        for images, targets in dataloader:
            # load data onto GPU/CPU
            images, targets = images.to(device), targets.to(device)
            
            # forward pass
            predictions = model(images)
            loss = criterion(predictions, targets)
            
            # backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{EPOCHS}   Loss: {avg_loss:.6f}")

    # save trained model
    torch.save(model.state_dict(), "robot_brain.pth")
    print("training done -> model saved as 'robot_brain.pth'")