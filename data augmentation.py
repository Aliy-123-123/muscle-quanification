import os
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF
import random
from tqdm import tqdm

# path
image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\UNetDataset2\images"
label_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\UNetDataset2\labels"

aug_image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Augmented2\images"
aug_label_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Augmented2\labels"

os.makedirs(aug_image_dir, exist_ok=True)
os.makedirs(aug_label_dir, exist_ok=True)

# how many images
augmentations_per_image = 5
target_size = (256, 256)

def apply_transform(image, label):
    if random.random() > 0.5:
        image = TF.hflip(image)
        label = TF.hflip(label)

    angle = random.uniform(-10, 10)
    image = TF.rotate(image, angle)
    label = TF.rotate(label.unsqueeze(0).float(), angle, interpolation=TF.InterpolationMode.NEAREST).squeeze(0).long()

    if random.random() > 0.5:
        translate = (random.uniform(-0.05, 0.05), random.uniform(-0.05, 0.05))
        image = TF.affine(image, angle=0, translate=translate, scale=1.0, shear=0)
        label = TF.affine(label.unsqueeze(0).float(), angle=0, translate=translate, scale=1.0, shear=0, interpolation=TF.InterpolationMode.NEAREST).squeeze(0).long()

    if random.random() > 0.5:
        gamma = random.uniform(0.7, 1.5)
        image = image ** gamma

    if random.random() > 0.5:
        noise = torch.randn_like(image) * 0.05
        image = torch.clamp(image + noise, 0, 1)

    return image, label

filenames = [f for f in os.listdir(label_dir) if f.endswith('.npy')]

print("Generating augmented dataset...")
for fname in tqdm(filenames):
    image_name = fname.replace('.npy', '.png')
    image_path = os.path.join(image_dir, image_name)
    label_path = os.path.join(label_dir, fname)

    image = Image.open(image_path).convert('L')
    label = np.load(label_path)

    image = TF.to_tensor(image)
    label = torch.from_numpy(label).long()

    for i in range(augmentations_per_image):
        aug_image, aug_label = apply_transform(image.clone(), label.clone())

        # Resize
        aug_image = TF.resize(aug_image, target_size)
        aug_label = TF.resize(aug_label.unsqueeze(0).float(), target_size, interpolation=TF.InterpolationMode.NEAREST).squeeze(0).long()

        # Save
        save_img_name = fname.replace('.npy', f'_aug{i}.png')
        save_lbl_name = fname.replace('.npy', f'_aug{i}.npy')

        TF.to_pil_image(aug_image).save(os.path.join(aug_image_dir, save_img_name))
        np.save(os.path.join(aug_label_dir, save_lbl_name), aug_label.numpy())

print("Augmentation finished.")
