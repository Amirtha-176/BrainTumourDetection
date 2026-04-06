import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load model
model = load_model("outputs/models/unet.h5")

# Load test image
img_path = "data/processed/images/img_1.png"

img = cv2.imread(img_path, 0)
img_resized = cv2.resize(img, (128,128)) / 255.0

# Predict
pred = model.predict(img_resized.reshape(1,128,128,1))[0]

# Show results
plt.figure(figsize=(10,4))

plt.subplot(1,3,1)
plt.imshow(img, cmap='gray')
plt.title("Original MRI")

plt.subplot(1,3,2)
plt.imshow(pred, cmap='gray')
plt.title("Predicted Tumor")

plt.subplot(1,3,3)
plt.imshow(img, cmap='gray')
plt.imshow(pred, cmap='jet', alpha=0.5)
plt.title("Overlay")

plt.show()