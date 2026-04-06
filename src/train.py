import os
import cv2
import numpy as np
from model import unet_model
from tensorflow.keras.optimizers import Adam

IMG_PATH = "data/processed/images"
MASK_PATH = "data/processed/masks"

images = []
masks = []

files = os.listdir(IMG_PATH)[:500]
print("Loading images...")

for file in files:
    img = cv2.imread(os.path.join(IMG_PATH, file), 0)
    mask = cv2.imread(os.path.join(MASK_PATH, file.replace("img","mask")), 0)

    img = cv2.resize(img, (128,128)) / 255.0
    mask = cv2.resize(mask, (128,128)) / 255.0

    images.append(img)
    masks.append(mask)

X = np.array(images).reshape(-1,128,128,1)
Y = np.array(masks).reshape(-1,128,128,1)

print("Dataset loaded:", X.shape)


model = unet_model()
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

model.fit(X, Y, epochs=2, batch_size=4)

os.makedirs("outputs/models", exist_ok=True)
model.save("outputs/models/unet.h5")

print("Model saved!")