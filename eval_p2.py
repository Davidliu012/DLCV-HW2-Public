import os
import cv2
import numpy as np
from sklearn.metrics import mean_squared_error


def load_images_from_folder(folder_path):
    images = {}
    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is not None:
            images[filename] = img
    return images


def calculate_mse_loss(folder1, folder2):
    images1 = load_images_from_folder(folder1)
    images2 = load_images_from_folder(folder2)

    mse_losses = []
    for filename, img1 in images1.items():
        if filename in images2:
            img2 = images2[filename]
            if img1.shape == img2.shape:
                mse = mean_squared_error(img1.flatten(), img2.flatten())
                mse_losses.append(mse)
            else:
                print(f"Skipping {filename} due to shape mismatch.")
        else:
            print(f"{filename} not found in both folders.")

    return mse_losses


# Usage
folder1 = "p2/output_dir"
folder2 = "p2/GT"
print(calculate_mse_loss(folder1, folder2))
