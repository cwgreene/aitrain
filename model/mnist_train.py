import struct
import numpy as np
import os
import argparse
from pathlib import Path
from PIL import Image

from jaxtyping import Array, Float, Int, PyTree  # https://github.com/google/jaxtyping

import equinox as eqx
import jax
import jax.numpy as jnp
import optax  # https://github.com/deepmind/optax
import torch  # https://pytorch.org
import torchvision  # https://pytorch.org

# Configure JAX memory management
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.25'

from cnn_model import CNN, loss, compute_accuracy

# Load Data
def load_idx_images(filename):
    with open(filename, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected magic number {magic} in {filename}")
        # Read remaining bytes as unsigned bytes
        data = np.frombuffer(f.read(), dtype=np.uint8)
        # Reshape into (num_images, rows, cols)
        data = data.reshape(num_images, rows, cols)
        return jnp.array(data)  # Convert to JAX array

def load_idx_labels(filename):
    with open(filename, 'rb') as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected magic number {magic} in {filename}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return jnp.array(data)  # Convert to JAX array

def load_mnist_web_dataset(data_dir="../data/MNIST_web"):
    """Load all images from MNIST_web directory structure"""
    images = []
    labels = []
    
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"MNIST_web directory not found at {data_path}")
        return jnp.array([]), jnp.array([])
    
    for digit_dir in range(10):
        digit_path = data_path / str(digit_dir)
        if not digit_path.exists():
            continue
            
        png_files = list(digit_path.glob("*.png"))
        print(f"Found {len(png_files)} images for digit {digit_dir}")
        
        for png_file in png_files:
            try:
                # Load image
                image = Image.open(png_file)
                image = image.convert('L')  # Ensure grayscale
                
                # Convert to numpy array
                img_array = np.array(image)
                
                # Normalize to match original MNIST preprocessing: [0, 255] -> [-1, 1]
                img_array = (img_array / 255.0 - 0.5) / 0.5
                
                # Add to lists
                images.append(img_array)
                labels.append(digit_dir)
                
            except Exception as e:
                print(f"Error loading {png_file}: {e}")
                continue
    
    if len(images) == 0:
        print("No MNIST_web images found")
        return jnp.array([]), jnp.array([])
    
    # Convert to JAX arrays with proper shape
    images = jnp.array(images)  # Shape: (N, 28, 28)
    labels = jnp.array(labels)  # Shape: (N,)
    
    print(f"Loaded {len(images)} MNIST_web images")
    return images, labels

class CombinedMNISTDataset(torch.utils.data.Dataset):
    """Custom dataset that combines original MNIST with MNIST_web images"""
    
    def __init__(self, original_dataset, web_images, web_labels, transform=None):
        self.original_dataset = original_dataset
        self.web_images = web_images
        self.web_labels = web_labels
        self.transform = transform
        self.web_start_idx = len(original_dataset)
        
    def __len__(self):
        return len(self.original_dataset) + len(self.web_images)
    
    def __getitem__(self, idx):
        if idx < self.web_start_idx:
            # Get from original MNIST dataset
            return self.original_dataset[idx]
        else:
            # Get from web dataset
            web_idx = idx - self.web_start_idx
            image = self.web_images[web_idx]  # Already normalized to [-1, 1]
            label = self.web_labels[web_idx]
            
            # Add channel dimension to match original MNIST format: (28, 28) -> (1, 28, 28)
            image = image[None, ...]  # Add channel dimension
            
            # Convert to torch tensors
            image = torch.tensor(np.array(image), dtype=torch.float32)
            label = torch.tensor(int(label), dtype=torch.long)
            
            return image, label

# Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
STEPS = 900
PRINT_EVERY = 30
SEED = 5678

key = jax.random.PRNGKey(SEED)

# loading data
normalise_data = torchvision.transforms.Compose(
    [
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5,), (0.5,)),
    ]
)
original_train_dataset = torchvision.datasets.MNIST(
    "MNIST",
    train=True,
    download=True,
    transform=normalise_data,
)
test_dataset = torchvision.datasets.MNIST(
    "MNIST",
    train=False,
    download=True,
    transform=normalise_data,
)

# Load MNIST_web data and combine with original dataset
web_images, web_labels = load_mnist_web_dataset()
if len(web_images) > 0:
    combined_train_dataset = CombinedMNISTDataset(
        original_train_dataset, web_images, web_labels
    )
    print(f"Combined dataset size: {len(combined_train_dataset)} "
          f"(Original: {len(original_train_dataset)}, Web: {len(web_images)})")
else:
    combined_train_dataset = original_train_dataset
    print(f"No web images found, using original dataset only: {len(original_train_dataset)}")

trainloader = torch.utils.data.DataLoader(
    combined_train_dataset, batch_size=BATCH_SIZE, shuffle=True
)
testloader = torch.utils.data.DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=True
)

# eval

def evaluate(model: CNN, testloader: torch.utils.data.DataLoader):
    """This function evaluates the model on the test dataset,
    computing both the average loss and the average accuracy.
    """
    avg_loss = 0
    avg_acc = 0
    for x, y in testloader:
        x = x.numpy()
        y = y.numpy()
        # Note that all the JAX operations happen inside `loss` and `compute_accuracy`,
        # and both have JIT wrappers, so this is fast.
        avg_loss += loss(model, x, y)
        avg_acc += compute_accuracy(model, x, y)
    return avg_loss / len(testloader), avg_acc / len(testloader)    

# train
def train(
    model: CNN,
    trainloader: torch.utils.data.DataLoader,
    testloader: torch.utils.data.DataLoader,
    optim: optax.GradientTransformation,
    steps: int,
    print_every: int,
) -> CNN:
    # Just like earlier: It only makes sense to train the arrays in our model,
    # so filter out everything else.
    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    # Always wrap everything -- computing gradients, running the optimiser, updating
    # the model -- into a single JIT region. This ensures things run as fast as
    # possible.
    @eqx.filter_jit
    def make_step(
        model: CNN,
        opt_state: PyTree,
        x: Float[Array, "batch 1 28 28"],
        y: Int[Array, " batch"],
    ):
        loss_value, grads = eqx.filter_value_and_grad(loss)(model, x, y)
        updates, opt_state = optim.update(
            grads, opt_state, eqx.filter(model, eqx.is_array)
        )
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss_value

    # Loop over our training dataset as many times as we need.
    def infinite_trainloader():
        while True:
            yield from trainloader

    for step, (x, y) in zip(range(steps), infinite_trainloader()):
        # PyTorch dataloaders give PyTorch tensors by default,
        # so convert them to NumPy arrays.
        x = x.numpy()
        y = y.numpy()
        model, opt_state, train_loss = make_step(model, opt_state, x, y)
        if (step % print_every) == 0 or (step == steps - 1):
            test_loss, test_accuracy = evaluate(model, testloader)
            print(
                f"{step=}, train_loss={train_loss.item()}, "
                f"test_loss={test_loss.item()}, test_accuracy={test_accuracy.item()}"
            )
    return model

def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description='Train MNIST CNN model')
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='trained_models/model_trained.eqx',
        help='Output file path for the trained model (default: trained_models/model_trained.eqx)'
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=STEPS,
        help=f'Number of training steps (default: {STEPS})'
    )
    parser.add_argument(
        '--learning-rate', '--lr',
        type=float,
        default=LEARNING_RATE,
        help=f'Learning rate (default: {LEARNING_RATE})'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=BATCH_SIZE,
        help=f'Batch size (default: {BATCH_SIZE})'
    )
    return parser.parse_args()

def main():
    args = parse_arguments()
    
    # Create output directory if it doesn't exist
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Training configuration:")
    print(f"  Output file: {args.output}")
    print(f"  Steps: {args.steps}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Batch size: {args.batch_size}")
    print()
    
    # Use command-line arguments
    optim = optax.adamw(args.learning_rate)
    model = CNN(jax.random.PRNGKey(0))
    
    # Update batch size if different from default
    global trainloader, testloader
    if args.batch_size != BATCH_SIZE:
        trainloader = torch.utils.data.DataLoader(
            combined_train_dataset, batch_size=args.batch_size, shuffle=True
        )
        testloader = torch.utils.data.DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=True
        )
    
    model = train(model, trainloader, testloader, optim, args.steps, PRINT_EVERY)
    print("Successfully trained!")
    
    # Save model to specified output file
    eqx.tree_serialise_leaves(args.output, model)
    print(f"Model saved to {args.output}")
    eqx.clear_caches() 

if __name__ == "__main__":
    main()
