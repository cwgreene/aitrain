import struct
import numpy as np
from PIL import Image
import json
import base64
import io

def load_idx_images(filename):
    with open(filename, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected magic number {magic} in {filename}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape(num_images, rows, cols)
        return data

def load_idx_labels(filename):
    with open(filename, 'rb') as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected magic number {magic} in {filename}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data

def extract_sample_images():
    # Load training data
    images = load_idx_images("./data/MNIST/raw/train-images-idx3-ubyte")
    labels = load_idx_labels("./data/MNIST/raw/train-labels-idx1-ubyte")
    
    # Extract one sample for each digit (0-9)
    samples = []
    found_digits = set()
    
    for i, (image, label) in enumerate(zip(images, labels)):
        if label not in found_digits:
            # Convert image to PIL Image
            pil_image = Image.fromarray(image, mode='L')
            
            # Convert to base64 for frontend use
            buffer = io.BytesIO()
            pil_image.save(buffer, format='PNG')
            image_base64 = base64.b64encode(buffer.getvalue()).decode()
            image_data_url = f"data:image/png;base64,{image_base64}"
            
            samples.append({
                'digit': int(label),
                'image_data': image_data_url,
                'index': i
            })
            
            found_digits.add(label)
            
            if len(found_digits) == 10:
                break
    
    # Sort by digit for consistent ordering
    samples.sort(key=lambda x: x['digit'])
    
    # Save to JSON file for frontend to use
    with open('./frontend/src/sample_data.json', 'w') as f:
        json.dump(samples, f, indent=2)
    
    print(f"Extracted {len(samples)} sample images")
    for sample in samples:
        print(f"Digit {sample['digit']}: index {sample['index']}")

if __name__ == "__main__":
    extract_sample_images()