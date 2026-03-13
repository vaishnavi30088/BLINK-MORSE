import os
import cv2
import numpy as np
import tensorflow as tf

# Define dataset path
DATASET_PATH = r"C:\eye-blink-morse-code\dataset\dataset"

IMG_SIZE = (64, 64)  # Resize images to 64x64
BATCH_SIZE = 32

# Function to load images and labels
def load_images(folder):
    images = []
    labels = []
    
    for label, category in enumerate(["Open_Eyes", "Closed_Eyes"]):  # 0: Open, 1: Closed
        folder_path = os.path.join(folder, category)
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, IMG_SIZE)
                img = img.astype("float32") / 255.0  # Normalize
                images.append(img)
                labels.append(label)
    
    return np.array(images), np.array(labels)

# Load training and testing data
X_train, y_train = load_images(os.path.join(DATASET_PATH, "train"))
X_test, y_test = load_images(os.path.join(DATASET_PATH, "test"))

# Save preprocessed dataset
np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)

print("Dataset preprocessed and saved successfully!")
