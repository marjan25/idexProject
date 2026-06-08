"""
Dataset classes for Super Resolution training
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


class AerialImageDataset(Dataset):
    """
    Custom dataset for aerial imagery super resolution.
    
    Expects directory structure:
        data_dir/
        ├── lr/
        │   ├── image1.png
        │   ├── image2.png
        │   └── ...
        └── hr/
            ├── image1.png
            ├── image2.png
            └── ...
    
    Args:
        data_dir (str): Root directory containing lr/ and hr/ subdirectories
        scale_factor (int): Upscaling factor
        transform (callable, optional): Transforms to apply to images
        mode (str): 'train' or 'val'
    """
    
    def __init__(self, data_dir, scale_factor=4, transform=None, mode='train'):
        self.data_dir = data_dir
        self.scale_factor = scale_factor
        self.transform = transform
        self.mode = mode
        
        # Get list of image files
        self.lr_dir = os.path.join(data_dir, 'lr')
        self.hr_dir = os.path.join(data_dir, 'hr')
        
        # Support multiple image formats
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        
        if os.path.exists(self.lr_dir) and os.path.exists(self.hr_dir):
            # Paired dataset mode
            self.image_files = []
            for fname in os.listdir(self.lr_dir):
                if os.path.splitext(fname)[1].lower() in valid_extensions:
                    hr_fname = fname  # Assume same filename in hr folder
                    if os.path.exists(os.path.join(self.hr_dir, hr_fname)):
                        self.image_files.append(fname)
        else:
            # Single directory mode - generate LR from HR
            self.hr_dir = data_dir
            self.image_files = []
            for fname in os.listdir(self.hr_dir):
                if os.path.splitext(fname)[1].lower() in valid_extensions:
                    self.image_files.append(fname)
            
            self.lr_dir = None
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        Get a sample from the dataset.
        
        Args:
            idx (int): Index of sample
            
        Returns:
            dict: {'lr': low_res_tensor, 'hr': high_res_tensor, 'filename': str}
        """
        fname = self.image_files[idx]
        
        if self.lr_dir is not None:
            # Load paired LR and HR images
            lr_path = os.path.join(self.lr_dir, fname)
            hr_path = os.path.join(self.hr_dir, fname)
            
            lr_image = Image.open(lr_path).convert('RGB')
            hr_image = Image.open(hr_path).convert('RGB')
        else:
            # Generate LR from HR by downsampling
            hr_path = os.path.join(self.hr_dir, fname)
            hr_image = Image.open(hr_path).convert('RGB')
            
            # Downscale using bicubic interpolation
            lr_width = hr_image.width // self.scale_factor
            lr_height = hr_image.height // self.scale_factor
            lr_image = hr_image.resize((lr_width, lr_height), Image.BICUBIC)
        
        # Apply transforms
        if self.transform:
            if isinstance(self.transform, dict):
                lr_tensor = self.transform['lr'](lr_image)
                hr_tensor = self.transform['hr'](hr_image)
            else:
                lr_tensor = self.transform(lr_image)
                hr_tensor = self.transform(hr_image)
        else:
            # Default transforms
            to_tensor = transforms.ToTensor()
            lr_tensor = to_tensor(lr_image)
            hr_tensor = to_tensor(hr_image)
        
        return {
            'lr': lr_tensor,
            'hr': hr_tensor,
            'filename': fname
        }


def create_dataloader(dataset, batch_size=16, num_workers=4, shuffle=True, pin_memory=True):
    """
    Create a DataLoader for the dataset.
    
    Args:
        dataset (Dataset): PyTorch dataset
        batch_size (int): Batch size
        num_workers (int): Number of worker processes for data loading
        shuffle (bool): Whether to shuffle the dataset
        pin_memory (bool): Whether to pin memory for faster GPU transfer
        
    Returns:
        DataLoader: PyTorch DataLoader
    """
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    return dataloader


# Import here to avoid circular dependency
try:
    from torchvision import transforms
except ImportError:
    transforms = None
