import base64
import io
import uuid
from pathlib import Path
import numpy as np
from PIL import Image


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