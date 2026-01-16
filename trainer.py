import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class RobDataset(Dataset):
    def __init__(self, csv_file, img_dir):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((64,64)),
            transforms.ToTensor()
        ])

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return self.transform(image), torch.tensor([row['x'], row['y'], row['z']], 
                                                   dtype=torch.float32)

class SimpleVisNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.maxPool2d(2), 
            nn.conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2), 
            nn.Conv2d(32,64,kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d())
        
        self.regressor = nn.Sequential(
            nn.Flatten(), nn.Linear(64*8*8, 128), nn.ReLU(), nn.Linear(128, 3))
        
        def forward(self, x):
            x = self.features(x)
            return self.regressor(x)
        
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleVisNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

dataset = RobDataset('dataset/labels.csv', 'dataset/images')
loader = DataLoader(dataset, batch_size=32, shuffle=True)

print(f"NOW training on {device}...")

for epoch in range(10):
    total_loss = 0
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), 'rob_brain.pth')


#control loop
model = SimpleVisNet().to(device)
model.load_state_dict(torch.load('rob_brain.pth'))
model.eval()

img_array, actual_target = get_image_and_target()
transform = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((64,64)), transforms.ToTensor()
])

for step in range(200):
    renderer.update_scene(data, camera="eye")
    current_img = renderer.render()

    input_tensor = transform(current_img).unsqueeze(0).to(device)
    with torch.no_grad():
        predicted_xyz = model(input_tensor).cpu().numpy()[0]

    hand_x = data.qpos[7]
    hand_y = data.qpos[8]

    error_x = predicted_xyz[0] - hand_x
    error_y = predicted_xyz[1] - hand_y

    gain = 0.1
    data.qvel[6] = error_x * gain 
    data.qvel[7] = error_y * gain

    mujoco.mj_step(model, data)

    if step % 20 == 0:
        print(f"Step {step}, Target: {actual_target[:2]}, Hand=:[{hand_x:.2f}, {hand_y:.2f}]")