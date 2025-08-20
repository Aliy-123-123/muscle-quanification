import os
import nrrd
import imageio
import numpy as np

# save each slice as an image and label file ，Visualize them .Normalize them


image_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\Group" # Original MRI directory
output_dir = r"H:\ucl graduation project\OneDrive_1_2025-4-12\Data\DataSliced_axial_normalized" # Output folder

# create Subdirectory
os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
os.makedirs(os.path.join(output_dir, "labels_visual"), exist_ok=True)
os.makedirs(os.path.join(output_dir, "labels_raw"), exist_ok=True)

# read mai and nrrd
image_files = sorted([f for f in os.listdir(image_dir) if f.startswith("MRI_")])
label_files = sorted([f for f in os.listdir(image_dir) if f.startswith("LMRI_")])

skipped = []

for img_file, lbl_file in zip(image_files, label_files):
    case_id = img_file.replace(".nrrd", "")

    try:
        img_path = os.path.join(image_dir, img_file)
        lbl_path = os.path.join(image_dir, lbl_file)

        image, _ = nrrd.read(img_path)
        label, _ = nrrd.read(lbl_path)

        if image.shape != label.shape:
            print(f"[跳过] 尺寸不一致: {case_id}")
            skipped.append(case_id)
            continue

        for z in range(image.shape[2]):
            name = f"{case_id}_z{z:03}"

            # ✅ Image normalization
            img_slice = image[:, :, z].astype(np.float32)
            vmin = np.percentile(img_slice, 1)
            vmax = np.percentile(img_slice, 99)

            if vmax - vmin < 1e-5:
                img_slice = np.zeros_like(img_slice, dtype=np.uint8)
            else:
                img_slice = np.clip(img_slice, vmin, vmax)
                img_slice = ((img_slice - vmin) / (vmax - vmin) * 255).astype(np.uint8)

            # save
            imageio.imwrite(os.path.join(output_dir, "images", f"{name}.png"), img_slice)

            # Label Slice Saving: Original + Visualization
            lbl_slice = label[:, :, z].astype(np.uint8)
            np.save(os.path.join(output_dir, "labels_raw", f"{name}.npy"), lbl_slice)
            debug_lbl = (lbl_slice * 255).astype(np.uint8)
            imageio.imwrite(os.path.join(output_dir, "labels_visual", f"{name}.png"), debug_lbl)

        print(f"✅ 切片完成: {case_id} → {image.shape[2]} slices")

    except Exception as e:
        print(f"[错误] 无法处理 {case_id}: {e}")
        skipped.append(case_id)

# skip
with open(os.path.join(output_dir, "skipped_cases.txt"), "w") as f:
    for name in skipped:
        f.write(name + "\n")
