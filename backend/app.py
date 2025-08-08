import base64
import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
import jax
import jax.numpy as jnp
import equinox as eqx

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Define the CNN model (same as in training script)
class CNN(eqx.Module):
    layers: list

    def __init__(self, key):
        key1, key2, key3, key4 = jax.random.split(key, 4)
        self.layers = [
            eqx.nn.Conv2d(1, 3, kernel_size=4, key=key1),
            eqx.nn.MaxPool2d(kernel_size=2),
            jax.nn.relu,
            jnp.ravel,
            eqx.nn.Linear(1728, 512, key=key2),
            jax.nn.sigmoid,
            eqx.nn.Linear(512, 64, key=key3),
            jax.nn.relu,
            eqx.nn.Linear(64, 10, key=key4),
            jax.nn.log_softmax,
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

# Global model variable
model = None

def load_model():
    """Load or train the model"""
    global model
    try:
        # Try to load pre-trained model
        model = eqx.tree_deserialise_leaves("../model_trained.eqx", CNN(jax.random.PRNGKey(0)))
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

@app.route('/predict', methods=['POST', 'OPTIONS'])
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
        prediction_logits = model(image_jax)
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

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("Loading model...")
    load_model()
    print("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=True)
