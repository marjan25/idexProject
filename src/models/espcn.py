"""
ESPCN (Efficient Sub-Pixel Convolutional Neural Network) for Super Resolution

This module implements the ESPCN architecture specifically optimized for aerial imagery.
Reference: Shi et al., "Real-Time Single Image and Video Super-Resolution Using an 
Efficient Sub-Pixel Convolutional Neural Network", CVPR 2016.
"""

import torch
import torch.nn as nn


class ESPCN(nn.Module):
    """
    Efficient Sub-Pixel Convolutional Neural Network for Super Resolution.
    
    Args:
        scale_factor (int): Upscaling factor (2, 3, or 4)
        num_channels (int): Number of input channels (default: 3 for RGB)
        num_filters (list): List of filter counts for each convolutional layer
        
    Attributes:
        features (nn.Sequential): Feature extraction layers
        upscale (nn.Conv2d): Sub-pixel convolution layer for upsampling
    """
    
    def __init__(self, scale_factor=4, num_channels=3, num_filters=None):
        super(ESPCN, self).__init__()
        
        if num_filters is None:
            # Default architecture optimized for aerial imagery
            num_filters = [64, 64, 32]
        
        self.scale_factor = scale_factor
        self.num_channels = num_channels
        
        # Feature extraction layers
        layers = []
        in_channels = num_channels
        
        for i, out_channels in enumerate(num_filters):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        
        self.features = nn.Sequential(*layers)
        
        # Sub-pixel convolution for upsampling
        # Outputs scale_factor^2 * num_channels channels for pixel shuffle
        self.upscale = nn.Conv2d(
            num_filters[-1],
            num_channels * (scale_factor ** 2),
            kernel_size=3,
            padding=1
        )
        
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input low-resolution image tensor of shape (B, C, H, W)
            
        Returns:
            torch.Tensor: Super-resolved image tensor of shape (B, C, H*scale, W*scale)
        """
        x = self.features(x)
        x = self.upscale(x)
        x = self.pixel_shuffle(x)
        return x
    
    def predict(self, x):
        """
        Make prediction with model in evaluation mode.
        
        Args:
            x (torch.Tensor): Input low-resolution image tensor
            
        Returns:
            torch.Tensor: Super-resolved image tensor
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)


def create_model(scale_factor=4, pretrained=False, checkpoint_path=None):
    """
    Factory function to create ESPCN model.
    
    Args:
        scale_factor (int): Upscaling factor
        pretrained (bool): Whether to load pretrained weights
        checkpoint_path (str): Path to checkpoint file if pretrained=True
        
    Returns:
        ESPCN: Initialized model
    """
    model = ESPCN(scale_factor=scale_factor)
    
    if pretrained and checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    
    return model
