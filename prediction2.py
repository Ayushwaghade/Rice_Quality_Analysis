import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import os
from matplotlib import pyplot as plt
from google.colab.patches import cv2_imshow


# Load trained deep learning model
model = load_model("rice_classification_model.h5")

# Define rice categories (must match categories used during training)
categories = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

os.makedirs("Extracted_Grains", exist_ok=True)
os.makedirs("Processed_Images", exist_ok=True)

def get_classification(ratio):
    """Classify rice grain based on aspect ratio"""
    ratio = round(ratio, 1)
    if ratio >= 3:
        return "(Slender)"
    elif 2.1 <= ratio < 3:
        return "(Medium)"
    elif 1.1 <= ratio < 2.1:
        return "(Bold)"
    else:
        return "(Round)"

def preprocess_image(img):
    """Preprocess image for model prediction"""
    img = cv2.resize(img, (50, 50))  
    img = img_to_array(img) / 255.0 
    img = np.expand_dims(img, axis=0)  
    return img

def predict_rice_category(img):
    """Predict rice type using trained model"""
    img = preprocess_image(img)
    prediction = model.predict(img)
    return categories[np.argmax(prediction)]

print("Starting particle detection...")

# Load and preprocess image
img = cv2.imread('demo.png')  # Change to your image filename
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
ret, binary = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)

# Morphological operations to refine the image
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
processed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

# Find contours (particles)
contours, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("No. of detected particles:", len(contours))

total_ar = 0
predictions = []

for i, cnt in enumerate(contours):
    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w) / h if h != 0 else 1
    if aspect_ratio < 1:
        aspect_ratio = 1 / aspect_ratio
    total_ar += aspect_ratio

    # Extract individual particle
    grain_img = img[y:y+h, x:x+w]
    grain_path = f"Extracted_Grains/grain_{i+1}.png"
    cv2.imwrite(grain_path, grain_img)

    # Predict category
    predicted_category = predict_rice_category(grain_img)
    predictions.append((i + 1, round(aspect_ratio, 2), get_classification(aspect_ratio), predicted_category))

# Compute average aspect ratio
avg_ar = total_ar / len(contours)
print("Average Aspect Ratio:", round(avg_ar, 2), get_classification(avg_ar))

# Print predictions
print("\nPredictions for detected particles:")
for grain_id, ar, shape, category in predictions:
    print(f"Particle {grain_id}: AR = {ar}, Shape = {shape}, Predicted Type = {category}")

# Display processed images
cv2.imwrite("Processed_Images/processed.png", processed)
cv2_imshow(processed) 
cv2.waitKey(0)
cv2.destroyAllWindows()