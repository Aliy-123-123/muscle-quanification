import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import SimpleITK as sitk
from PIL import Image
from torchvision import transforms
from Unet_model import UNetWithDropout  # 替换成你的模型类名

# ====== path ======
slice_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Eachslice\MRI_III\images"
nrrd_path = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\original_data\LMRI_III.nrrd"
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
slice_thickness = spacing[2]
voxel_volume = spacing[0] * spacing[1] * spacing[2]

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

    # area
    pred_area = np.sum(pred_mask_resized) * pixel_area
    gt_area = np.sum(label_slice) * pixel_area
  

    # save
    results.append((z_index, pred_area, gt_area))

# ======  ======
results.sort()
z_indices, pred_areas, gt_areas = zip(*results)

# ====== 1: sum======
volume_simple = sum(pred_areas) * slice_thickness

# ====== 2: Trapezoidal Rule ======
volume_trapz = np.trapz(pred_areas, dx=slice_thickness)

# ====== 3: subslice ======
volume_subslice = 0
for i in range(len(pred_areas)-1):
    A_i = pred_areas[i]
    A_ip1 = pred_areas[i+1]
    A_mid = (A_i + A_ip1) / 2

    part1 = A_i * (slice_thickness / 2)
    part2 = A_mid * (slice_thickness / 2)

    volume_subslice += part1 + part2

# ====== real：NRRD ======
gt_voxels = np.sum(nrrd_array > 0)
gt_volume = gt_voxels * voxel_volume

# ====== contrast======
def print_result(name, v):
    error = abs(v - gt_volume)
    rel_error = error / gt_volume * 100 if gt_volume > 0 else 0
    print(f"{name}: {v:.2f} mm³")
    print(f"误差: {error:.2f} mm³, 相对误差: {rel_error:.2f}%")
    print("")

print("======volume contrast======")
print(f"real: {gt_volume:.2f} mm³\n")
print_result("sum", volume_simple)
print_result("Trapezoidal", volume_trapz)
print_result("subspace", volume_subslice)

# ====== plot ======
plt.figure(figsize=(8,5))
plt.plot(z_indices, pred_areas, 'bo-', label='Predicted per Slice')
plt.plot(z_indices, gt_areas, 'rx-', label='Ground Truth per Slice')
plt.xlabel("Slice Index",fontsize=16)
plt.ylabel("Area (mm²)",fontsize=16)
#plt.title("Predicted vs Ground Truth Area per Slice")
plt.legend()
plt.tight_layout()
plt.show()
