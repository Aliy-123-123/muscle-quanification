import os
import shutil
import numpy as np



#Filter out promising images and labeled slices from the original slice data and copy them to a new directory
#as the dataset for training the UNet model


# 🧭 path in
image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\DataSliced_axial_normalized\images"
label_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\DataSliced_axial_normalized\labels_raw"

# 🗂️ path out
output_image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\UNetDataset\images"
output_label_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\UNetDataset\labels"
os.makedirs(output_image_dir, exist_ok=True)
os.makedirs(output_label_dir, exist_ok=True)

# ✅ Screening promising areas
kept = 0
skipped = 0

for fname in sorted(os.listdir(label_dir)):
    if fname.endswith(".npy"):
        label_path = os.path.join(label_dir, fname)
        image_path = os.path.join(image_dir, fname.replace(".npy", ".png"))

        
        label = np.load(label_path)
        if np.count_nonzero(label) > 0:
            shutil.copy(image_path, os.path.join(output_image_dir, os.path.basename(image_path)))
            shutil.copy(label_path, os.path.join(output_label_dir, fname))
            kept += 1
        else:
            skipped += 1

print(f"✅ 已处理完毕：保留有标签切片 {kept} 张，跳过无标签切片 {skipped} 张。")
