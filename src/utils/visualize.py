"""
Visualization utilities for Super Resolution
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def load_image(image_path):
    """
    Load an image from file.
    
    Args:
        image_path (str): Path to image file
        
    Returns:
        torch.Tensor: Image tensor of shape (1, C, H, W) normalized to [0, 1]
    """
    image = Image.open(image_path).convert('RGB')
    transform = transforms.ToTensor()
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor


def save_image(image_tensor, output_path, denormalize=True):
    """
    Save an image tensor to file.
    
    Args:
        image_tensor (torch.Tensor): Image tensor of shape (C, H, W) or (1, C, H, W)
        output_path (str): Output file path
        denormalize (bool): Whether to denormalize the image (if it was normalized with ImageNet stats)
    """
    # Remove batch dimension if present
    if image_tensor.dim() == 4:
        image_tensor = image_tensor.squeeze(0)
    
    # Convert to numpy
    image_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
    
    # Denormalize if needed
    if denormalize:
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = image_np * std + mean
    
    # Clip to valid range
    image_np = np.clip(image_np, 0, 1)
    
    # Convert to PIL Image and save
    image_pil = Image.fromarray((image_np * 255).astype(np.uint8))
    image_pil.save(output_path)


def visualize_results(lr_image, sr_image, hr_image=None, save_path=None):
    """
    Visualize low-resolution, super-resolved, and high-resolution images side by side.
    
    Args:
        lr_image (torch.Tensor): Low-resolution input image
        sr_image (torch.Tensor): Super-resolved output image
        hr_image (torch.Tensor, optional): Ground truth high-resolution image
        save_path (str, optional): Path to save the visualization
    """
    fig, axes = plt.subplots(1, 3 if hr_image is not None else 2, figsize=(15, 5))
    
    # Helper function to prepare image for display
    def prepare_image(img_tensor):
        img = img_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = img * std + mean
        img = np.clip(img, 0, 1)
        return img
    
    # Display LR image (upscaled for visualization)
    lr_upscaled = torch.nn.functional.interpolate(
        lr_image, scale_factor=4, mode='bicubic', align_corners=False
    )
    axes[0].imshow(prepare_image(lr_upscaled))
    axes[0].set_title('Low Resolution (Upscaled)')
    axes[0].axis('off')
    
    # Display SR image
    axes[1].imshow(prepare_image(sr_image))
    axes[1].set_title('Super Resolution')
    axes[1].axis('off')
    
    # Display HR image if available
    if hr_image is not None:
        axes[2].imshow(prepare_image(hr_image))
        axes[2].set_title('Ground Truth')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_comparison_grid(images_dict, save_path=None):
    """
    Create a grid comparison of multiple images.
    
    Args:
        images_dict (dict): Dictionary mapping labels to image tensors
                           e.g., {'Bicubic': img1, 'ESPCN': img2, 'Ground Truth': img3}
        save_path (str, optional): Path to save the grid
    """
    n_images = len(images_dict)
    fig, axes = plt.subplots(1, n_images, figsize=(5 * n_images, 5))
    
    if n_images == 1:
        axes = [axes]
    
    for idx, (label, img_tensor) in enumerate(images_dict.items()):
        # Prepare image
        img = img_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = img * std + mean
        img = np.clip(img, 0, 1)
        
        axes[idx].imshow(img)
        axes[idx].set_title(label)
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison grid saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


# Import here to avoid circular dependency
try:
    from torchvision import transforms
except ImportError:
    pass
