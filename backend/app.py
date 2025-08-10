import base64
import io
import sys
import os
import time
import uuid
from pathlib import Path
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
import jax
import jax.numpy as jnp
import equinox as eqx

# Add model directory to path
sys.path.append(str(Path(__file__).parent.parent / 'model'))
from cnn_model import CNN
from database import record_image_submission, get_submissions

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend


# Global model variable
model = None

def load_model():
    """Load or train the model"""
    global model
    try:
        # Try to load pre-trained model
        model = eqx.tree_deserialise_leaves("../model/trained_models/model_trained.eqx", CNN(jax.random.PRNGKey(0)))
        print("Loaded pre-trained model")
    except:
        # If no saved model, create a new one (you'd need to train it)
        print("No saved model found, creating new model (untrained)")
        model = CNN(jax.random.PRNGKey(0))

def preprocess_image(image_data: str) -> tuple[np.ndarray, str]:
    """Convert base64 image to 28x28 grayscale array and return both array and scaled image as base64"""
    # Remove data URL prefix
    if image_data.startswith('data:image'):
        image_data = image_data.split(',')[1]
    
    # Decode base64
    image_bytes = base64.b64decode(image_data)
    
    # Open with PIL
    image = Image.open(io.BytesIO(image_bytes))
    print(image)
    
    # Convert to grayscale
    image = image.convert('L')
    
    # Resize to 28x28
    image_28x28 = image.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Convert scaled image to base64 for frontend display
    scaled_image_buffer = io.BytesIO()
    image_28x28.save(scaled_image_buffer, format='PNG')
    scaled_image_base64 = base64.b64encode(scaled_image_buffer.getvalue()).decode()
    scaled_image_data_url = f"data:image/png;base64,{scaled_image_base64}"
    
    # Convert to numpy array and normalize
    image_array = np.array(image_28x28)
    print(f"Original image stats: min={image_array.min()}, max={image_array.max()}, mean={image_array.mean():.3f}")
    
    # Check if inversion is needed - try both ways
    # For debugging: try without inversion first
    image_array = 255 - image_array
    print(image_array)
    
    # Normalize to [-1, 1] (same as training)
    image_array = (image_array / 255.0 - 0.5) / 0.5
    print(f"Normalized image stats: min={image_array.min():.3f}, max={image_array.max():.3f}, mean={image_array.mean():.3f}")
    
    # Add channel dimension: (28, 28) -> (1, 28, 28)
    image_array = image_array[np.newaxis, ...]
    print(f"Final shape: {image_array.shape}")
    
    return image_array, scaled_image_data_url

def create_image_filepath(label: int) -> Path:
    """Create a unique filepath for saving an image to the dataset"""
    # Create data directory path
    data_dir = Path(__file__).parent.parent / 'data' / 'MNIST_web' / str(label)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate unique filename with UUID
    unique_id = str(uuid.uuid4())
    filename = f"web_{unique_id}.png"
    filepath = data_dir / filename
    
    return filepath

def save_image_to_dataset(image_array: np.ndarray, filepath: Path) -> str:
    """Save the processed image to the specified filepath"""
    
    # Convert array back to image format (remove channel dimension and denormalize)
    # image_array is (1, 28, 28) and normalized to [-1, 1]
    img_data = image_array[0]  # Remove channel dimension: (28, 28)
    
    # Denormalize from [-1, 1] to [0, 255]
    img_data = (img_data * 0.5 + 0.5) * 255
    img_data = np.clip(img_data, 0, 255).astype(np.uint8)
    
    # Since we inverted the image during preprocessing, invert it back for storage
    img_data = 255 - img_data
    
    # Save as PNG
    image = Image.fromarray(img_data, mode='L')
    image.save(filepath)
    
    return str(filepath)

def image_file_to_base64(filepath: str) -> str:
    """Convert an image file to base64 data URL"""
    try:
        with open(filepath, 'rb') as image_file:
            image_data = image_file.read()
            base64_data = base64.b64encode(image_data).decode()
            return f"data:image/png;base64,{base64_data}"
    except Exception as e:
        print(f"Error converting image {filepath} to base64: {e}")
        return None

@app.route('/api/submissions', methods=['GET', 'OPTIONS'])
def get_all_submissions():
    """Retrieve all image submissions from the database with base64 encoded images"""
    # Handle OPTIONS preflight request
    if request.method == 'OPTIONS':
        response = jsonify({})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        response.headers.add('Access-Control-Allow-Methods', 'GET, OPTIONS')
        return response
    
    try:
        # Get all submissions from database
        submissions = get_submissions()
        
        # Convert to JSON format with base64 images
        result = []
        for submission in submissions:
            # Convert image file to base64
            image_base64 = image_file_to_base64(submission.filepath)
            
            submission_data = {
                'id': submission.id,
                'submission_date': submission.submission_date.isoformat(),
                'label': submission.label,
                'created_at': submission.created_at.isoformat(),
                'image_base64': image_base64
            }
            result.append(submission_data)
        
        return jsonify({
            'submissions': result,
            'total': len(result)
        })
    
    except Exception as e:
        print(f"Error retrieving submissions: {e}")
        return jsonify({'error': f'Failed to retrieve submissions: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST', 'OPTIONS'])
def predict():
    # Handle OPTIONS preflight request
    if request.method == 'OPTIONS':
        response = jsonify({})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        response.headers.add('Access-Control-Allow-Methods', 'POST, OPTIONS')
        return response
    
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Preprocess the image
        image_array, scaled_image_url = preprocess_image(data['image'])
        
        # Convert to JAX array
        image_jax = jnp.array(image_array)
        
        # Make prediction
        prediction_logits, activations = model(image_jax, activations=True)
        print(f"activations",sum(a.nbytes for a in activations))
        print(f"Prediction logits: {prediction_logits}")
        predicted_digit = int(jnp.argmax(prediction_logits))
        print(f"Predicted digit: {predicted_digit}")
        
        # Get confidence scores
        probabilities = jnp.exp(prediction_logits)  # Convert from log-softmax
        confidence = float(jnp.max(probabilities))
        print(f"Confidence: {confidence:.3f}, All probs: {probabilities}")
        
        return jsonify({
            'prediction': predicted_digit,
            'confidence': confidence,
            'probabilities': probabilities.tolist(),
            'scaled_image': scaled_image_url
        })
    
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/submit-labeled', methods=['POST', 'OPTIONS'])
def submit_labeled():
    """Accept a labeled image and its digit classification for training purposes"""
    # Handle OPTIONS preflight request
    if request.method == 'OPTIONS':
        response = jsonify({})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        response.headers.add('Access-Control-Allow-Methods', 'POST, OPTIONS')
        return response
    
    try:
        data = request.get_json()
        
        # Validate required fields
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        if 'label' not in data:
            return jsonify({'error': 'No label provided'}), 400
        
        # Validate label is valid digit (0-9)
        try:
            label = int(data['label'])
            if label < 0 or label > 9:
                return jsonify({'error': 'Label must be a digit between 0 and 9'}), 400
        except (ValueError, TypeError):
            return jsonify({'error': 'Label must be a valid integer'}), 400
        
        # Preprocess the image
        image_array, scaled_image_url = preprocess_image(data['image'])
        
        # Create filepath and save the image to the MNIST_web dataset
        filepath = create_image_filepath(label)
        saved_path = save_image_to_dataset(image_array, filepath)
        
        # Record the submission in the database
        submission_id = record_image_submission(saved_path, label)
        print(f"Saved labeled image: label={label}, path={saved_path}, submission_id={submission_id}")
        
        return jsonify({
            'status': 'success',
            'message': 'Labeled image saved to training dataset',
            'label': label
        })
    
    except Exception as e:
        print(f"Error processing labeled image: {e}")
        return jsonify({'error': f'Failed to process labeled image: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("Loading model...")
    load_model()
    print("Starting Flask server...")
    app.run(host='127.0.0.1', port=5000, debug=True)
