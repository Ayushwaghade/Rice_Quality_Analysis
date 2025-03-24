import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.preprocessing.image import img_to_array, load_img

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load trained model
model = tf.keras.models.load_model("model/rice_classification_model.h5")
class_labels = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

def get_classification(ratio):
    """Classify rice grain based on aspect ratio"""
    ratio = round(ratio, 1)
    if ratio >= 3:
        return "Slender"
    elif 2.1 <= ratio < 3:
        return "Medium"
    elif 1.1 <= ratio < 2.1:
        return "Bold"
    else:
        return "Round"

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
    return class_labels[np.argmax(prediction)]

@app.route("/")
def index():
    return render_template('index.html')

@app.route('/predictSingle', methods=['POST'])
def predict_single():
    """Predict a single grain"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    image = request.files['image']
    if image.filename == '':
        return jsonify({'error': 'No selected image'}), 400
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], image.filename)
    image.save(filepath)
    
    img = cv2.imread(filepath)
    predicted_category = predict_rice_category(img)
    
    result = {
        'predicted_category': predicted_category,
        'image': f'/static/uploads/{image.filename}'
    }
    return jsonify(result)

@app.route('/predictMultiple', methods=['POST'])
def predict_multiple():
    """Predict multiple grains in an image"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    image = request.files['image']
    if image.filename == '':
        return jsonify({'error': 'No selected image'}), 400
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], image.filename)
    image.save(filepath)

    img = cv2.imread(filepath)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_ar = 0
    predictions = []

    for i, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h if h != 0 else 1
        if aspect_ratio < 1:
            aspect_ratio = 1 / aspect_ratio
        total_ar += aspect_ratio

        grain_img = img[y:y+h, x:x+w]
        predicted_category = predict_rice_category(grain_img)
        
        predictions.append({
            'grain_id': i + 1,
            'aspect_ratio': round(aspect_ratio, 2),
            'shape': get_classification(aspect_ratio),
            'predicted_category': predicted_category
        })

    avg_ar = total_ar / len(contours) if len(contours) > 0 else 0
    result = {
        'total_grains': len(contours),
        'average_ar': round(avg_ar, 2),
        'shape_classification': get_classification(avg_ar),
        'predictions': predictions,
        'image': f'/static/uploads/{image.filename}'
    }
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)
