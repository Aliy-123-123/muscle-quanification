import os
import glob
import random
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
from Unet_model import UNetWithDropout
from Unet_Dataset_Aug import MRISegmentationDataset

# Best trial parameters from Optuna
best_params = {
    'lr': 0.0004420457225296011,
    'weight_decay': 0.0001870991222906368,
    'optimizer': 'SGD',
    'dropout_rate': 0.3456527324580439
}

# Training settings
batch_size = 16
epochs = 100
patience = 10  # early stopping patience
min_epochs = 60  # Minimum number of epochs before early stopping
image_size = (256, 256)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set dataset paths
image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Augmented2\images"
label_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Augmented2\labels"

# Get all image-label path pairs
image_paths = glob.glob(os.path.join(image_dir, "*.png"))
label_paths = [os.path.join(label_dir, os.path.basename(p).replace('.png', '.npy')) for p in image_paths]

# Filter only pairs where label file exists
pairs = [(img, lbl) for img, lbl in zip(image_paths, label_paths) if os.path.exists(lbl)]
random.seed(42)
random.shuffle(pairs)

# Split by ratio (80% train, 10% val, 10% test)
n_total = len(pairs)
n_train = int(0.8 * n_total)
n_val = int(0.1 * n_total)
train_pairs = pairs[:n_train]
val_pairs = pairs[n_train:n_train+n_val]
test_pairs = pairs[n_train+n_val:]

train_dataset = MRISegmentationDataset(
    [p[0] for p in train_pairs], [p[1] for p in train_pairs], transform=False)
val_dataset = MRISegmentationDataset(
    [p[0] for p in val_pairs], [p[1] for p in val_pairs], transform=False)
test_dataset = MRISegmentationDataset(
    [p[0] for p in test_pairs], [p[1] for p in test_pairs], transform=False)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Define Dice Loss
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = torch.softmax(preds, dim=1)[:, 1, :, :]
        targets = targets.float()
        intersection = (preds * targets).sum(dim=(1, 2))
        union = preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

def dice_score(preds, targets, smooth=1e-6):
    preds = torch.argmax(preds, dim=1).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(1, 2))
    union = preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    return ((2. * intersection + smooth) / (union + smooth)).mean().item()

# Initialize model
model = UNetWithDropout(dropout_rate=best_params['dropout_rate']).to(device)
criterion = DiceLoss()

if best_params['optimizer'] == 'Adam':
    optimizer = optim.Adam(model.parameters(), lr=best_params['lr'], weight_decay=best_params['weight_decay'])
elif best_params['optimizer'] == 'SGD':
    optimizer = optim.SGD(model.parameters(), lr=best_params['lr'], weight_decay=best_params['weight_decay'], momentum=0.9)
else:
    optimizer = optim.RMSprop(model.parameters(), lr=best_params['lr'], weight_decay=best_params['weight_decay'], momentum=0.9)

train_dice_history = []
val_dice_history = []
best_val_dice = 0
patience_counter = 0

for epoch in range(epochs):
    model.train()
    total_train_dice = 0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_dice += dice_score(outputs, labels)

    avg_train_dice = total_train_dice / len(train_loader)
    train_dice_history.append(avg_train_dice)

    model.eval()
    total_val_dice = 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} - Validation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_val_dice += dice_score(outputs, labels)

    avg_val_dice = total_val_dice / len(val_loader)
    val_dice_history.append(avg_val_dice)
    print(f"Epoch {epoch+1}: Train Dice = {avg_train_dice:.4f}, Val Dice = {avg_val_dice:.4f}")

    if avg_val_dice > best_val_dice:
        best_val_dice = avg_val_dice
        patience_counter = 0
        os.makedirs("results", exist_ok=True)
        torch.save(model.state_dict(), "results/best_model16.pth")
    else:
        patience_counter += 1
        if epoch + 1 >= min_epochs and patience_counter >= patience:
            print(f"⏹️ Early stopping at epoch {epoch+1}")
            break

# Save and plot
df = pd.DataFrame({
    'epoch': list(range(1, len(train_dice_history)+1)),
    'train_dice': train_dice_history,
    'val_dice': val_dice_history
})
df.to_csv("results/final_training_dice.csv", index=False)

plt.figure()
plt.plot(df['epoch'], df['train_dice'], label='Train Dice')
plt.plot(df['epoch'], df['val_dice'], label='Val Dice')
plt.xlabel('Epoch')
plt.ylabel('Dice Score')
plt.title('Training and Validation Dice Score')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/dice_score_plot.png")
plt.show()

# Final Test Evaluation
model.load_state_dict(torch.load("results/best_model16.pth"))
model.eval()
total_test_dice = 0
with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_test_dice += dice_score(outputs, labels)

avg_test_dice = total_test_dice / len(test_loader)
print(f"\n🎯 Final Test Dice Score: {avg_test_dice:.4f}")
