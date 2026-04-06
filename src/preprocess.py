import nibabel as nib
import numpy as np
import cv2
import os

# ===== PATHS =====
RAW_PATH = "data/raw/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
SAVE_IMG = "data/processed/images"
SAVE_MASK = "data/processed/masks"

# ===== CREATE FOLDERS =====
os.makedirs(SAVE_IMG, exist_ok=True)
os.makedirs(SAVE_MASK, exist_ok=True)

count = 0

# ===== LOOP THROUGH PATIENTS =====
for patient in os.listdir(RAW_PATH):
    patient_path = os.path.join(RAW_PATH, patient)

    # Skip if not a folder
    if not os.path.isdir(patient_path):
        continue

    files = os.listdir(patient_path)

    try:
        # Find correct files automatically
        flair_file = [f for f in files if "flair" in f][0]
        mask_file = [f for f in files if "seg" in f][0]
    except IndexError:
        print(f"Skipping {patient} (files missing)")
        continue

    # Load MRI + mask
    flair = nib.load(os.path.join(patient_path, flair_file)).get_fdata()
    mask = nib.load(os.path.join(patient_path, mask_file)).get_fdata()

    # ===== LOOP THROUGH SLICES =====
    for i in range(flair.shape[2]):
        img_slice = flair[:, :, i]
        mask_slice = mask[:, :, i]

        # Skip empty slices (no tumor)
        if np.max(mask_slice) == 0:
            continue

        # Normalize image (0–255)
        img_slice = cv2.normalize(img_slice, None, 0, 255, cv2.NORM_MINMAX)
        img_slice = img_slice.astype(np.uint8)

        # Convert mask to binary
        mask_slice[mask_slice > 0] = 1
        mask_slice = (mask_slice * 255).astype(np.uint8)

        # Save images
        cv2.imwrite(f"{SAVE_IMG}/img_{count}.png", img_slice)
        cv2.imwrite(f"{SAVE_MASK}/mask_{count}.png", mask_slice)

        count += 1

    print(f"Processed: {patient}")

print("\n✅ DONE!")
print("Total slices saved:", count)