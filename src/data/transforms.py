"""
Data transforms for Super Resolution training and inference
"""

import random
import torch
from torchvision import transforms


def get_transforms(mode='train', scale_factor=4):
    """
    Get data transforms for training or validation.
    
    Args:
        mode (str): 'train' or 'val'
        scale_factor (int): Upscaling factor
        
    Returns:
        dict: Dictionary containing transforms for LR and HR images
    """
    if mode == 'train':
        # Training transforms with augmentation
        train_transforms = {
            'lr': transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ]),
            'hr': transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        }
        return train_transforms
    
    elif mode == 'val':
        # Validation transforms (no augmentation)
        val_transforms = {
            'lr': transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ]),
            'hr': transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        }
        return val_transforms
    
    else:
        raise ValueError(f"Mode must be 'train' or 'val', got {mode}")


class RandomCrop(object):
    """Random crop for aerial imagery patches."""
    
    def __init__(self, crop_size):
        self.crop_size = crop_size
    
    def __call__(self, lr_image, hr_image):
        """
        Apply random crop to both LR and HR images.
        
        Args:
            lr_image: Low resolution image (PIL Image)
            hr_image: High resolution image (PIL Image)
            
        Returns:
            tuple: Cropped (lr_image, hr_image)
        """
        lr_width, lr_height = lr_image.size
        hr_width, hr_height = hr_image.size
        
        # Calculate crop coordinates
        left = random.randint(0, lr_width - self.crop_size)
        top = random.randint(0, lr_height - self.crop_size)
        
        lr_crop = lr_image.crop((left, top, left + self.crop_size, top + self.crop_size))
        
        # Scale crop coordinates for HR image
        scale = hr_width // lr_width
        hr_left = left * scale
        hr_top = top * scale
        hr_crop = hr_image.crop((hr_left, hr_top, 
                                  hr_left + self.crop_size * scale, 
                                  hr_top + self.crop_size * scale))
        
        return lr_crop, hr_crop


class ResizeForScale(object):
    """Resize LR image to create paired LR-HR dataset from HR images."""
    
    def __init__(self, scale_factor):
        self.scale_factor = scale_factor
    
    def __call__(self, hr_image):
        """
        Downscale HR image to create LR counterpart.
        
        Args:
            hr_image: High resolution image (PIL Image)
            
        Returns:
            tuple: (lr_image, hr_image)
        """
        lr_width = hr_image.width // self.scale_factor
        lr_height = hr_image.height // self.scale_factor
        
        lr_image = hr_image.resize((lr_width, lr_height), 
                                    resample=Image.BICUBIC)
        
        return lr_image, hr_image


# Import PIL here to avoid issues if not installed
try:
    from PIL import Image
except ImportError:
    pass
