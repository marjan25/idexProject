"""
Inference script for Super Resolution model
"""

import os
import argparse
import torch
from PIL import Image
from torchvision import transforms
import numpy as np

from src.models import ESPCN


def load_model(model_path, device='cpu'):
    """
    Load a trained model from checkpoint.
    
    Args:
        model_path (str): Path to model checkpoint
        device (str): Device to load model on ('cpu' or 'cuda')
        
    Returns:
        tuple: (model, scale_factor)
    """
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get scale factor from config if available, otherwise default to 4
    if 'config' in checkpoint:
        scale_factor = checkpoint['config'].get('scale_factor', 4)
    else:
        scale_factor = 4
    
    model = ESPCN(scale_factor=scale_factor)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model, scale_factor


def load_image(image_path):
    """
    Load and preprocess an image for inference.
    
    Args:
        image_path (str): Path to input image
        
    Returns:
        tuple: (image_tensor, original_image)
    """
    original_image = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(original_image).unsqueeze(0)
    
    return image_tensor, original_image


def save_image(image_tensor, output_path, denormalize=True):
    """
    Save an image tensor to file.
    
    Args:
        image_tensor (torch.Tensor): Image tensor
        output_path (str): Output file path
        denormalize (bool): Whether to denormalize the image
    """
    # Remove batch dimension
    if image_tensor.dim() == 4:
        image_tensor = image_tensor.squeeze(0)
    
    # Convert to numpy
    image_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
    
    # Denormalize
    if denormalize:
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = image_np * std + mean
    
    # Clip and convert to uint8
    image_np = np.clip(image_np, 0, 1)
    image_np = (image_np * 255).astype(np.uint8)
    
    # Save
    image_pil = Image.fromarray(image_np)
    image_pil.save(output_path)
    print(f"Saved super-resolved image to {output_path}")


def process_image(model, lr_tensor, device, tile_size=None, tile_overlap=16):
    """
    Process an image with optional tiling for large images.
    
    Args:
        model (nn.Module): Trained super resolution model
        lr_tensor (torch.Tensor): Low-resolution image tensor
        device (str): Device to use
        tile_size (int, optional): Size of tiles for processing large images
        tile_overlap (int): Overlap between tiles
        
    Returns:
        torch.Tensor: Super-resolved image tensor
    """
    model.eval()
    
    if tile_size is None:
        # Process entire image at once
        with torch.no_grad():
            lr_tensor = lr_tensor.to(device)
            sr_tensor = model(lr_tensor)
    else:
        # Process in tiles to avoid OOM
        sr_tensor = tile_process(model, lr_tensor, device, tile_size, tile_overlap)
    
    return sr_tensor


def tile_process(model, lr_tensor, device, tile_size, overlap):
    """
    Process image in overlapping tiles and merge results.
    
    Args:
        model (nn.Module): Trained model
        lr_tensor (torch.Tensor): Input image tensor
        device (str): Device
        tile_size (int): Tile size
        overlap (int): Overlap between tiles
        
    Returns:
        torch.Tensor: Merged super-resolved image
    """
    _, _, h, w = lr_tensor.shape
    scale_factor = model.scale_factor
    
    # Calculate tile dimensions in output space
    tile_size_out = tile_size * scale_factor
    overlap_out = overlap * scale_factor
    
    # Initialize output tensor
    sr_tensor = torch.zeros(
        1, 3, h * scale_factor, w * scale_factor,
        dtype=lr_tensor.dtype,
        device=lr_tensor.device
    )
    weight_map = torch.zeros_like(sr_tensor)
    
    # Process tiles
    stride = tile_size - overlap
    
    for i in range(0, h, stride):
        for j in range(0, w, stride):
            # Extract tile
            i_end = min(i + tile_size, h)
            j_end = min(j + tile_size, w)
            
            tile_lr = lr_tensor[:, :, i:i_end, j:j_end]
            
            # Process tile
            with torch.no_grad():
                tile_sr = model(tile_lr.to(device))
            
            # Place in output
            i_out = i * scale_factor
            j_out = j * scale_factor
            i_end_out = i_end * scale_factor
            j_end_out = j_end * scale_factor
            
            sr_tensor[:, :, i_out:i_end_out, j_out:j_end_out] += tile_sr.cpu()
            
            # Create weight map for blending
            tile_weight = torch.ones_like(tile_sr)
            
            # Apply feathering at edges
            if overlap > 0:
                feather = np.arange(overlap) / overlap
                if i > 0:
                    tile_weight[:, :, :overlap, :] *= torch.FloatTensor(feather).view(-1, 1, 1).to(tile_weight.device)
                if i_end < h:
                    tile_weight[:, :, -overlap:, :] *= torch.FloatTensor(feather[::-1]).view(-1, 1, 1).to(tile_weight.device)
                if j > 0:
                    tile_weight[:, :, :, :overlap] *= torch.FloatTensor(feather).view(1, -1, 1).to(tile_weight.device)
                if j_end < w:
                    tile_weight[:, :, :, -overlap:] *= torch.FloatTensor(feather[::-1]).view(1, -1, 1).to(tile_weight.device)
            
            weight_map[:, :, i_out:i_end_out, j_out:j_end_out] += tile_weight.cpu()
    
    # Normalize by weight map
    sr_tensor = sr_tensor / weight_map.clamp(min=1e-6)
    
    return sr_tensor


def main(args):
    """Main inference function."""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model_path}")
    model, scale_factor = load_model(args.model_path, device)
    print(f"Model loaded with scale factor: {scale_factor}x")
    
    # Check if processing directory or single image
    if os.path.isdir(args.input):
        # Process all images in directory
        os.makedirs(args.output, exist_ok=True)
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        
        image_files = [f for f in os.listdir(args.input) 
                      if os.path.splitext(f)[1].lower() in image_extensions]
        
        print(f"Found {len(image_files)} images to process")
        
        for fname in image_files:
            input_path = os.path.join(args.input, fname)
            output_path = os.path.join(args.output, f"sr_{fname}")
            
            print(f"\nProcessing {fname}...")
            process_single_image(model, input_path, output_path, device, args)
    else:
        # Process single image
        process_single_image(model, args.input, args.output, device, args)


def process_single_image(model, input_path, output_path, device, args):
    """Process a single image."""
    # Load image
    print(f"Loading image: {input_path}")
    lr_tensor, original_image = load_image(input_path)
    
    print(f"Input size: {original_image.size}")
    
    # Process image
    print("Running super resolution...")
    sr_tensor = process_image(
        model, lr_tensor, device,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap
    )
    
    # Save result
    print(f"Saving output to {output_path}")
    save_image(sr_tensor, output_path)
    
    # Print output size
    _, _, h, w = sr_tensor.shape
    print(f"Output size: {w}x{h} ({model.scale_factor}x upscaling)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Super Resolution Inference')
    parser.add_argument('--model_path', type=str, required=True, 
                       help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input image or directory')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to output image or directory')
    parser.add_argument('--tile_size', type=int, default=None,
                       help='Tile size for processing large images (optional)')
    parser.add_argument('--tile_overlap', type=int, default=16,
                       help='Overlap between tiles (default: 16)')
    
    args = parser.parse_args()
    main(args)
