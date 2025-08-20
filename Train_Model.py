import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

from Unet_model import UNet3Layer, UNet4Layer, UNet5Layer, UNetWithDropout, UNetWider
from Unet_Dataset_Aug import MRISegmentationDataset
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# path
image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\UNetDataset\images"
label_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\UNetDataset\labels"
batch_size = 4
epochs = 60
learning_rate = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# dataset load
full_dataset = MRISegmentationDataset(image_dir, label_dir, transform=True, target_size=(256, 256))
total_len = len(full_dataset)
train_size = int(0.8 * total_len)
val_size = int(0.1 * total_len)
test_size = total_len - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(full_dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42))
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Dice and IoU 

def dice_score(preds, targets, smooth=1e-6):
    preds = torch.argmax(preds, dim=1).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(1, 2))
    union = preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    return ((2. * intersection + smooth) / (union + smooth)).mean()

def iou_score(preds, targets, smooth=1e-6):
    preds = torch.argmax(preds, dim=1).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(1, 2))
    union = preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2)) - intersection
    return ((intersection + smooth) / (union + smooth)).mean()

# Dice Loss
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

# model list
models = {
    "UNet3Layer": UNet3Layer(),
    "UNet4Layer": UNet4Layer(),
    "UNet5Layer": UNet5Layer(),
    "UNetWithDropout": UNetWithDropout(dropout_rate=0.3),
    "UNetWider": UNetWider()
}

# save train history
history_dice = {}
history_iou = {}
history_train_loss = {}
history_val_loss = {}
history_test_loss = {}

# Train all the models
for name, model in models.items():
    
    if os.path.exists(f"best_{name}.pth") and \
            os.path.exists(f"history_dice_{name}.pth") and \
            os.path.exists(f"history_iou_{name}.pth"):
        print(f"{name} already trained. Skipping...")
        history_dice[name] = torch.load(f"history_dice_{name}.pth")
        history_iou[name] = torch.load(f"history_iou_{name}.pth")
        history_train_loss[name] = torch.load(f"history_train_loss_{name}.pth")
        history_val_loss[name] = torch.load(f"history_val_loss_{name}.pth")
        history_test_loss[name] = torch.load(f"history_test_loss_{name}.pth")
        continue





    print(f"\nTraining {name}")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = DiceLoss()

    dice_curve = []
    iou_curve = []
    train_losses = []
    val_losses = []
    test_losses = []
    best_dice = 0

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
        train_losses.append(total_train_loss / len(train_loader))

        model.eval()
        dice_epoch = 0
        iou_epoch = 0
        total_val_loss = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                dice_epoch += dice_score(outputs, labels).item()
                iou_epoch += iou_score(outputs, labels).item()

        avg_dice = dice_epoch / len(val_loader)
        avg_iou = iou_epoch / len(val_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {avg_val_loss:.4f} | Dice: {avg_dice:.4f} | IoU: {avg_iou:.4f}")

        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(model.state_dict(), f"best_{name}.pth")

        dice_curve.append(avg_dice)
        iou_curve.append(avg_iou)

    # test
    model.eval()
    total_test_loss = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_test_loss += loss.item()
    avg_test_loss = total_test_loss / len(test_loader)
    test_losses = [avg_test_loss] * epochs

    # save
    torch.save(dice_curve, f"history_dice_{name}.pth")
    torch.save(iou_curve, f"history_iou_{name}.pth")
    torch.save(train_losses, f"history_train_loss_{name}.pth")
    torch.save(val_losses, f"history_val_loss_{name}.pth")
    torch.save(test_losses, f"history_test_loss_{name}.pth")

    history_dice[name] = dice_curve
    history_iou[name] = iou_curve
    history_train_loss[name] = train_losses
    history_val_loss[name] = val_losses
    history_test_loss[name] = test_losses

# dice contrast
plt.figure(figsize=(10, 6))
for name, curve in history_dice.items():
    plt.plot(curve, label=name)
plt.title("Dice Score per Epoch Comparison")
plt.xlabel("Epoch")
plt.ylabel("Dice Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("dice_comparison.png")
plt.show()

#  Loss plot（Train / Val / Test）
for name in models.keys():
    plt.figure(figsize=(10, 6))
    plt.plot(history_train_loss[name], label='Train Loss')
    plt.plot(history_val_loss[name], label='Val Loss')
    plt.plot(history_test_loss[name], label='Test Loss')
    plt.title(f"Loss Curve per Epoch - {name}")
    plt.xlabel("Epoch")
    plt.ylabel("Dice Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"loss_curve_{name}.png")
    plt.close()

# best dice
print("\nBest Dice Score Summary:")
for name in models.keys():
    dice_curve = history_dice[name]
    best_dice = max(dice_curve)
    print(f"{name}: Best Dice = {best_dice:.4f}")
