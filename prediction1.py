import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# Load the trained model
model = tf.keras.models.load_model("rice_classification_model.h5")  

# Define class labels (ensure they match the training dataset)
class_labels = ['Arborio', 'Basmati', 'Ipsala', 'Jasmine', 'Karacadag']  

def preprocess_image(img_path):
    """Load and preprocess an image for prediction."""
    img = image.load_img(img_path, target_size=(50, 50))  # Resize to match training size
    img_array = image.img_to_array(img)  
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0
    return img_array

def predict_image(img_path, show_image=True):
    """Predict the class of a given image."""
    processed_img = preprocess_image(img_path)
    prediction = model.predict(processed_img)
    predicted_class = class_labels[np.argmax(prediction)]
    
    if show_image:
        plt.imshow(image.load_img(img_path))
        plt.title(f"Predicted: {predicted_class}")
        plt.axis("off")
        plt.show()
    
    return predicted_class

def predict_multiple_images(image_paths):
    """Predict multiple images and return results in a dictionary."""
    results = {}
    for img_path in image_paths:
        results[img_path] = predict_image(img_path, show_image=False)
    return results

# Example usage
if __name__ == "__main__":
    image_paths = ["Jasmine.jpg", "Ipsala.jpg", "Karacadag.jpg", "Arborio.jpg", "Basmati.jpg"] 
    predictions = predict_multiple_images(image_paths)
    for img, pred in predictions.items():
        print(f"Prediction for {img}: {pred}")
