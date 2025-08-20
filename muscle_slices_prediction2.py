import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import SimpleITK as sitk
from PIL import Image
from torchvision import transforms
from Unet_model import UNetWithDropout  

# ====== path ======
slice_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Eachslice\MRI_XXV\images"
nrrd_path = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\original_data\LMRI_XXV.nrrd"
#model_path = r"H:\pycharm\UCL\results\best_model16.pth"
model_path = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\OneDrive_1_2025-6-25\best_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image_size = (256, 256)

# ====== load model ======
model = UNetWithDropout()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ====== read NRRD label and spacing ======
nrrd_img = sitk.ReadImage(nrrd_path)
nrrd_array = sitk.GetArrayFromImage(nrrd_img)
spacing = nrrd_img.GetSpacing()
pixel_area = spacing[0] * spacing[1]

# ====== preprocess ======
transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor()
])

# ====== save ======
results = []

# ====== Traverse all slice images ======
for filename in sorted(os.listdir(slice_dir)):
    if not filename.endswith(".png"):
        continue
    z_index = int(filename.split("_z")[-1].split(".")[0])
    img_path = os.path.join(slice_dir, filename)
    img_pil = Image.open(img_path).convert("L")
    input_tensor = transform(img_pil).unsqueeze(0).to(device)
    original_size = img_pil.size  # (width, height)

    # predict
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.sigmoid(output).cpu().numpy()[0, 0]
        pred_mask_bin = 1 - (pred_mask > 0.5).astype(np.uint8)

    # resize
    label_slice = nrrd_array[z_index, :, :]
    target_size = (label_slice.shape[1], label_slice.shape[0])
    pred_mask_resized = np.array(
        Image.fromarray(pred_mask_bin * 255).resize(target_size, resample=Image.Resampling.NEAREST)
    ) // 255

    # area calculate
    pred_pixels = np.sum(pred_mask_resized)
    gt_pixels = np.sum(label_slice)
    pred_area = pred_pixels * pixel_area
    gt_area = gt_pixels * pixel_area
    rel_error = abs(pred_area - gt_area) / gt_area * 100 if gt_area > 0 else 0

    # Dice score
    intersection = np.sum((pred_mask_resized == 1) & (label_slice == 1))
    dice = (2. * intersection) / (pred_pixels + gt_pixels) if (pred_pixels + gt_pixels) > 0 else 0

    # save
    results.append((z_index, pred_pixels, gt_pixels, pred_area, gt_area, rel_error, dice))

# ====== plot ======
results.sort()
z_indices, pred_pixels_list, gt_pixels_list, pred_areas, gt_areas, errors, dices = zip(*results)

fig, axs = plt.subplots(1, 2, figsize=(12, 5))

axs[0].plot(z_indices, pred_pixels_list, 'bo-', label='Predicted')
axs[0].plot(z_indices, gt_pixels_list, 'rx-', label='Ground Truth')
axs[0].set_title("Foreground Pixel Count per Slice")
axs[0].set_xlabel("Slice Index")
axs[0].set_ylabel("Pixel Count")
axs[0].legend()

axs[1].plot(z_indices, pred_areas, 'bo-', label='Predicted')
axs[1].plot(z_indices, gt_areas, 'rx-', label='Ground Truth')
axs[1].set_title("Foreground Area per Slice (mm²)")
axs[1].set_xlabel("Slice Index")
axs[1].set_ylabel("Area (mm²)")
axs[1].legend()

plt.tight_layout()
plt.show()
