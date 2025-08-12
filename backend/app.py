import sys
import os
import time
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS
import jax
import jax.numpy as jnp
import equinox as eqx

# Configure JAX memory management
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.10'

# Add model directory to path
sys.path.append(str(Path(__file__).parent.parent / 'model'))
from cnn_model import CNN
from database import record_image_submission, get_submissions, ModelPath, get_model_paths
from image_processing import preprocess_image, create_image_filepath, save_image_to_dataset, image_file_to_base64

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend


# Global models list: [(model, model_info), ...]
models = []

def load_model_by_id(model_id: int = None):
    """Load a specific model by ID and add it to the models list"""
    global models
    
    # If model_id is None, load default model
    if model_id is None:
        try:
            model = eqx.tree_deserialise_leaves("../model/trained_models/model_trained.eqx", CNN(jax.random.PRNGKey(0)))
            print("Loaded default pre-trained model")
            # Create a dummy model info for the default model
            class DefaultModelInfo:
                id = 0
                name = "default"
                path = "../model/trained_models/model_trained.eqx"
                description = "Default model"
            model_info = DefaultModelInfo()
            models.append((model, model_info))
            return model, model_info
        except Exception as e:
            print(f"No saved model found, creating new model (untrained): {e}")
            model = CNN(jax.random.PRNGKey(0))
            class DefaultModelInfo:
                id = 0
                name = "default"
                path = "../model/trained_models/model_trained.eqx"
                description = "Default model (untrained)"
            model_info = DefaultModelInfo()
            models.append((model, model_info))
            return model, model_info
    else:
        # Find model info by ID
        all_models = get_model_paths()
        model_info = next((m for m in all_models if m.id == model_id), None)
        if not model_info:
            raise ValueError(f"Model with ID {model_id} not found")
    
    # Check if model is already loaded
    for loaded_model, loaded_info in models:
        if loaded_info.id == model_info.id:
            print(f"Model {model_info.name} (ID: {model_info.id}) already loaded")
            return loaded_model, loaded_info
    
    # Load the model from the specified path
    try:
        model = eqx.tree_deserialise_leaves(model_info.path, CNN(jax.random.PRNGKey(0)))
        models.append((model, model_info))
        print(f"Loaded model: {model_info.name} (ID: {model_info.id}) from {model_info.path}")
        return model, model_info
    except Exception as e:
        print(f"Failed to load model {model_info.name}: {e}")
        raise

def get_model_by_id(model_id: int):
    """Get a loaded model by ID, loading it if necessary"""
    # First check if model is already loaded
    for model, model_info in models:
        if model_info.id == model_id:
            return model, model_info
    
    # If not loaded, load it
    return load_model_by_id(model_id)

def load_default_model():
    """Load the default model on startup"""
    try:
        load_model_by_id()
        print("Default model loaded successfully")
    except Exception as e:
        print(f"Failed to load default model: {e}")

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
        
        # Get model ID from request (optional, defaults to first loaded model)
        model_id = data.get('model_id')
        
        # Get the appropriate model
        if model_id is not None:
            try:
                model, model_info = get_model_by_id(model_id)
            except Exception as e:
                return jsonify({'error': f'Failed to load model {model_id}: {str(e)}'}), 400
        else:
            # Use first available model if no specific model requested
            if not models:
                return jsonify({'error': 'No models loaded'}), 500
            model, model_info = models[0]
        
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
            'scaled_image': scaled_image_url,
            'model_id': model_info.id,
            'model_name': model_info.name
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

@app.route('/api/models', methods=['GET', 'OPTIONS'])
def get_available_models():
    """Get list of all available models from database"""
    # Handle OPTIONS preflight request
    if request.method == 'OPTIONS':
        response = jsonify({})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        response.headers.add('Access-Control-Allow-Methods', 'GET, OPTIONS')
        return response
    
    try:
        # Get all models from database
        all_models = get_model_paths()
        
        # Convert to JSON format
        models_data = []
        for model_info in all_models:
            model_data = {
                'id': model_info.id,
                'name': model_info.name,
                'path': model_info.path,
                'description': model_info.description,
                'is_active': model_info.is_active,
                'created_at': model_info.created_at.isoformat(),
                'updated_at': model_info.updated_at.isoformat()
            }
            models_data.append(model_data)
        
        return jsonify({
            'models': models_data,
            'total': len(models_data)
        })
    
    except Exception as e:
        print(f"Error retrieving models: {e}")
        return jsonify({'error': f'Failed to retrieve models: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'models_loaded': len(models),
        'loaded_models': [{'id': info.id, 'name': info.name} for _, info in models]
    })

if __name__ == '__main__':
    print("Loading default model...")
    load_default_model()
    print("Starting Flask server...")
    app.run(host='127.0.0.1', port=5000, debug=True)
