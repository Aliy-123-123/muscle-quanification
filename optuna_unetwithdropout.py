import os
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm  # 
from Unet_model import UNetWithDropout
from Unet_Dataset_Aug import MRISegmentationDataset
from optuna.storages import RDBStorage

# Settings
image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Augmented2\images"
label_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Augmented2\labels"
batch_size = 8
epochs = 20
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset
dataset = MRISegmentationDataset(image_dir, label_dir, transform=True, target_size=(256, 256))
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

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

def dice_score(preds, targets, smooth=1e-6):
    preds = torch.argmax(preds, dim=1).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(1, 2))
    union = preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    return ((2. * intersection + smooth) / (union + smooth)).mean().item()

# Optuna objective
def objective(trial):
    lr = trial.suggest_float("lr", 3e-5, 6e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 5e-4, log=True)
    optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "SGD"])
    dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.45)

    model = UNetWithDropout(dropout_rate=dropout_rate).to(device)
    criterion = DiceLoss()

    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)

    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_dice': []}

    # train loop
    for epoch in tqdm(range(epochs), desc=f"Trial {trial.number}", leave=False):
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

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0
        total_val_dice = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                total_val_dice += dice_score(outputs, labels)

        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_dice = total_val_dice / len(val_loader)

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_dice'].append(avg_val_dice)

    # Save training history
    os.makedirs("optuna_logs", exist_ok=True)
    df = pd.DataFrame(history)
    df.to_csv(f"optuna_logs/trial_{trial.number}_log.csv", index=False)

    return history['val_dice'][-1]  # Return final epoch's Dice score

# Run study
if __name__ == "__main__":
    storage = RDBStorage(url="sqlite:///optuna_study.db")

    study = optuna.create_study(
        study_name="unet_dropout_tuning3",
        direction="maximize",
        storage=storage,
        load_if_exists=True
    )
    print(f"Resuming study: {study.study_name}, {len(study.trials)} trials completed")
    n_target_trials = 50
    completed_trials = [t for t in study.trials if t.state.name == "COMPLETE"]
    remaining = n_target_trials - len(completed_trials)

    print(f"🧠 Completed: {len(completed_trials)} / {n_target_trials}")
    print(f"⏳ Remaining: {remaining} trial(s) to run")

    # Trial-level进度条
    if remaining > 0:
        pbar = tqdm(total=remaining, desc="Optuna Trials")
        def callback(study, trial):
            pbar.update(1)
        study.optimize(objective, n_trials=remaining, callbacks=[callback])
        pbar.close()
    else:
        print("🎉 All trials already completed.")

    print("Best trial:")
    print(study.best_trial.params)

    # Plot best trial
    best_log = pd.read_csv(f"optuna_logs/trial_{study.best_trial.number}_log.csv")
    plt.plot(best_log['epoch'], best_log['val_dice'], label="Val Dice")
    plt.plot(best_log['epoch'], best_log['train_loss'], label="Train Loss")
    plt.plot(best_log['epoch'], best_log['val_loss'], label="Val Loss")
    plt.xlabel("Epoch")
    plt.title("Best Trial Training Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("best_trial_plot.png")
    plt.show()

    # Plot all final Dice scores
    completed = [t for t in study.trials if t.state.name == "COMPLETE"]
    final_scores = [t.value for t in completed]
    trial_ids = [t.number for t in completed]
    best_id = study.best_trial.number

    plt.figure()
    plt.bar(trial_ids, final_scores, color=["red" if i == best_id else "gray" for i in trial_ids])
    plt.xlabel("Trial Number")
    plt.ylabel("Final Val Dice")
    plt.title("Final Dice Scores Across All Trials")
    plt.tight_layout()
    plt.savefig("all_trials_dice.png")
    plt.show()
