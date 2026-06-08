"""
Inference utilities for Super Resolution models
"""

import torch
import numpy as np
from PIL import Image


def load_model_checkpoint(model, checkpoint_path, device='cuda'):
    """Load model weights from checkpoint file"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    return model


def postprocess_image(tensor):
    """Convert model output tensor to PIL Image"""
    # Ensure tensor is on CPU and detach from graph
    tensor = tensor.cpu().detach()
    
    # Clamp values to [0, 1] range
    tensor = torch.clamp(tensor, 0.0, 1.0)
    
    # Remove batch dimension if present
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    # Convert from CHW to HWC format
    tensor = tensor.permute(1, 2, 0)
    
    # Convert to numpy array and scale to [0, 255]
    img_array = (tensor.numpy() * 255.0).astype(np.uint8)
    
    # Create PIL Image
    return Image.fromarray(img_array)


def preprocess_image(image, target_size=None):
    """Preprocess input image for model inference"""
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif not hasattr(image, 'convert'):
        raise ValueError("Input must be a PIL Image or file path")
    
    if target_size:
        image = image.resize(target_size, Image.LANCZOS)
    
    return image


def tiled_inference(model, image, tile_size=256, overlap=32, scale_factor=4, device='cuda'):
    """
    Perform super resolution on large images using tiling
    
    Args:
        model: Super resolution model
        image: Input PIL Image
        tile_size: Size of each tile (before upscaling)
        overlap: Overlap between tiles to avoid boundary artifacts
        scale_factor: Upscaling factor
        device: Device to run inference on
    
    Returns:
        Super-resolved PIL Image
    """
    model.eval()
    width, height = image.size
    
    # Calculate output dimensions
    out_width = width * scale_factor
    out_height = height * scale_factor
    tile_out_size = tile_size * scale_factor
    overlap_out = overlap * scale_factor
    
    # Create output image
    output_image = Image.new('RGB', (out_width, out_height), color=(0, 0, 0))
    
    # Process tiles
    for y in range(0, height, tile_size - overlap):
        for x in range(0, width, tile_size - overlap):
            # Extract tile
            right = min(x + tile_size, width)
            bottom = min(y + tile_size, height)
            tile = image.crop((x, y, right, bottom))
            
            # Preprocess tile
            tile_tensor = torch.from_numpy(np.array(tile).astype(np.float32) / 255.0)
            if len(tile_tensor.shape) == 2:
                tile_tensor = torch.stack([tile_tensor] * 3, dim=-1)
            tile_tensor = tile_tensor.permute(2, 0, 1).unsqueeze(0).to(device)
            
            # Inference
            with torch.no_grad():
                output_tile = model(tile_tensor)
            
            # Post-process
            output_tile = postprocess_image(output_tile)
            
            # Calculate output coordinates
            out_x = x * scale_factor
            out_y = y * scale_factor
            
            # Paste into output image
            output_image.paste(output_tile, (out_x, out_y))
    
    return output_image
