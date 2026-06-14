import numpy as np
import torch
from PIL import Image

# Human-readable labels matching the dataset outputs (0 to 9)
CLOTHING_LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def preprocess_sketch(sketch_input):
    """Processes raw sketch input into a normalized 28x28 tensor."""
    if sketch_input is None: 
        return None
        
    img_raw = sketch_input.get("composite", sketch_input) if isinstance(sketch_input, dict) else sketch_input

    # Process drawing: White background, Grayscale conversion, Resize to 28x28
    pil_img = Image.fromarray(img_raw).convert("RGBA")
    white_bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
    flattened = Image.alpha_composite(white_bg, pil_img).convert("L")
    resized = flattened.resize((28, 28))

    # Match the textbook style: Black background, white lines
    final_np = 255 - np.array(resized)
    final_np = (final_np / 255.0 - 0.5) / 0.5 # Apply standard scale normalization

    return torch.tensor(final_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0)