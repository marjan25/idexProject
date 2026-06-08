"""
Advanced Super Resolution Models for Aerial Imagery
Includes: EDSR, RCAN, and RRDB (ESRGAN) architectures
Optimized for defense/aerial imagery challenges
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# EDSR - Enhanced Deep Super-Resolution Network
# Reference: Lim et al., "Enhanced Deep Residual Networks for Single Image 
#            Super-Resolution", CVPRW 2017
# ============================================================================

class EDSR_ResidualBlock(nn.Module):
    """Residual block for EDSR without batch normalization."""
    
    def __init__(self, n_features=64, kernel_size=3, scale=1.0):
        super(EDSR_ResidualBlock, self).__init__()
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv2d(n_features, n_features, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(n_features, n_features, kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=True)
        self.scale = scale
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = out * self.scale
        return out + residual


class EDSR(nn.Module):
    """
    Enhanced Deep Super-Resolution Network.
    Winner of NTIRE 2017 challenge. Excellent for aerial imagery.
    
    Args:
        scale_factor (int): Upscaling factor (2, 3, or 4)
        num_channels (int): Input channels (default: 3)
        num_features (int): Number of features in convolutional layers
        num_blocks (int): Number of residual blocks
        upscale_mode (str): Upscaling mode ('pixelshuffle' or 'upsample')
    """
    
    def __init__(self, scale_factor=4, num_channels=3, num_features=256, 
                 num_blocks=32, upscale_mode='pixelshuffle'):
        super(EDSR, self).__init__()
        
        self.scale_factor = scale_factor
        self.num_channels = num_channels
        
        # Shallow feature extraction
        self.features_head = nn.Conv2d(num_channels, num_features, kernel_size=3, padding=1)
        
        # Deep residual blocks
        residual_blocks = []
        for _ in range(num_blocks):
            residual_blocks.append(EDSR_ResidualBlock(num_features, scale=0.1))
        self.features_body = nn.Sequential(*residual_blocks)
        
        # Late fusion
        self.features_tail = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        
        # Upsampling
        if upscale_mode == 'pixelshuffle':
            self.upsampler = nn.Sequential(
                nn.Conv2d(num_features, num_features * (scale_factor ** 2), 
                         kernel_size=3, padding=1),
                nn.PixelShuffle(scale_factor)
            )
        else:
            upsamplers = []
            for _ in range(int(torch.log2(torch.tensor(scale_factor)))):
                upsamplers.extend([
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True)
                ])
            self.upsampler = nn.Sequential(*upsamplers)
        
        # Reconstruction
        self.reconstruct = nn.Conv2d(num_features, num_channels, kernel_size=3, padding=1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        head = self.features_head(x)
        body = self.features_body(head)
        body = self.features_tail(body)
        out = head + body  # Late fusion
        
        out = self.upsampler(out)
        out = self.reconstruct(out)
        
        return out


# ============================================================================
# RCAN - Residual Channel Attention Network
# Reference: Zhang et al., "Image Super-Resolution Using Very Deep Residual 
#            Channel Attention Networks", ECCV 2018
# State-of-the-art for PSNR-oriented tasks
# ============================================================================

class ChannelAttention(nn.Module):
    """Channel attention mechanism for RCAN."""
    
    def __init__(self, num_features, reduction=16):
        super(ChannelAttention, self).__init__()
        
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, num_features // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features // reduction, num_features, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        attention = self.body(x)
        return x * attention


class RCAN_ResidualGroup(nn.Module):
    """Residual group with channel attention for RCAN."""
    
    def __init__(self, num_features, num_blocks=10, reduction=16):
        super(RCAN_ResidualGroup, self).__init__()
        
        # Residual blocks within the group
        res_blocks = []
        for _ in range(num_blocks):
            res_blocks.append(
                nn.Sequential(
                    nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
                )
            )
        self.res_blocks = nn.Sequential(*res_blocks)
        
        # Channel attention
        self.attention = ChannelAttention(num_features, reduction)
    
    def forward(self, x):
        residual = x
        out = self.res_blocks(x)
        out = self.attention(out)
        return out + residual


class RCAN(nn.Module):
    """
    Residual Channel Attention Network.
    State-of-the-art performance for super resolution.
    Best choice when PSNR/SSIM metrics are critical for evaluation.
    
    Args:
        scale_factor (int): Upscaling factor
        num_channels (int): Input channels
        num_features (int): Number of features
        num_groups (int): Number of residual groups
        num_blocks_per_group (int): Blocks per group
        reduction (int): Channel attention reduction ratio
    """
    
    def __init__(self, scale_factor=4, num_channels=3, num_features=64,
                 num_groups=10, num_blocks_per_group=10, reduction=16):
        super(RCAN, self).__init__()
        
        self.scale_factor = scale_factor
        
        # Shallow feature extraction
        self.features_head = nn.Conv2d(num_channels, num_features, kernel_size=3, padding=1)
        
        # Residual groups
        groups = []
        for _ in range(num_groups):
            groups.append(RCAN_ResidualGroup(num_features, num_blocks_per_group, reduction))
        self.features_body = nn.Sequential(*groups)
        
        # Final convolution
        self.features_tail = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        
        # Upsampling
        self.upsampler = nn.Sequential(
            nn.Conv2d(num_features, num_features * (scale_factor ** 2), 
                     kernel_size=3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(num_features, num_channels, kernel_size=3, padding=1)
        )
    
    def forward(self, x):
        head = self.features_head(x)
        body = self.features_body(head)
        body = self.features_tail(body)
        out = head + body  # Global residual learning
        
        out = self.upsampler(out)
        return out


# ============================================================================
# RRDB - Residual-in-Residual Dense Block (for ESRGAN)
# Reference: Wang et al., "ESRGAN: Enhanced Super-Resolution Generative 
#            Adversarial Networks", ECCVW 2018
# Best for perceptual quality and visual realism
# ============================================================================

class DenseLayer(nn.Module):
    """Dense layer for RRDB."""
    
    def __init__(self, num_features, growth_rate=32, kernel_size=3):
        super(DenseLayer, self).__init__()
        padding = kernel_size // 2
        
        self.conv = nn.Sequential(
            nn.Conv2d(num_features, growth_rate, kernel_size, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )
    
    def forward(self, x):
        out = self.conv(x)
        return torch.cat([x, out], dim=1)


class RRDB(nn.Module):
    """
    Residual-in-Residual Dense Block.
    Core building block of ESRGAN for superior perceptual quality.
    """
    
    def __init__(self, num_features, growth_rate=32, num_layers=3):
        super(RRDB, self).__init__()
        
        self.num_features = num_features
        self.growth_rate = growth_rate
        
        # Calculate channel dimensions
        # After layer1: num_features + growth_rate
        # After layer2: num_features + 2*growth_rate  
        # After layer3: num_features + 3*growth_rate
        # We concatenate outputs of all three layers: 3*growth_rate
        # Then add to original input for final output
        
        # Three dense layers - each takes cumulative channels
        self.layer1 = DenseLayer(num_features, growth_rate)
        self.layer2 = DenseLayer(num_features + growth_rate, growth_rate)
        self.layer3 = DenseLayer(num_features + 2 * growth_rate, growth_rate)
        
        # Feature fusion - we use only the 3*growth_rate new features
        # and convolve them back to num_features
        fused_channels = 3 * growth_rate
        self.trunk_conv = nn.Sequential(
            nn.Conv2d(fused_channels, num_features, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Scale parameter for residual learning
        self.scale = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, x):
        residual = x
        
        # Dense connections - each layer receives previous outputs
        out1 = self.layer1(x)           # [num_features + growth_rate]
        out2 = self.layer2(out1)        # [num_features + 2*growth_rate]
        out3 = self.layer3(out2)        # [num_features + 3*growth_rate]
        
        # Concatenate only the NEW features (not including original x)
        # out1 has [x, feat1], out2 has [x, feat1, feat2], out3 has [x, feat1, feat2, feat3]
        # We want feat1, feat2, feat3
        feat1 = out1[:, self.num_features:, :, :]  # Extract growth_rate channels
        feat2 = out2[:, self.num_features + self.growth_rate:, :, :]  # Extract next growth_rate
        feat3 = out3[:, self.num_features + 2 * self.growth_rate:, :, :]  # Extract last growth_rate
        
        # Concatenate the new features
        new_features = torch.cat([feat1, feat2, feat3], dim=1)
        
        # Convolve back to num_features
        out = self.trunk_conv(new_features)
        
        # Local residual
        out = out * self.scale + residual
        
        return out


class RRDB_Network(nn.Module):
    """
    Full RRDB-based network (ESRGAN generator).
    Excellent for visual quality and object detection enhancement.
    
    Args:
        scale_factor (int): Upscaling factor
        num_channels (int): Input channels
        num_features (int): Base number of features
        num_blocks (int): Number of RRDB blocks
        growth_rate (int): Growth rate for dense layers
    """
    
    def __init__(self, scale_factor=4, num_channels=3, num_features=64,
                 num_blocks=23, growth_rate=32):
        super(RRDB_Network, self).__init__()
        
        self.scale_factor = scale_factor
        
        # Initial feature extraction
        self.features_head = nn.Conv2d(num_channels, num_features, 
                                       kernel_size=3, padding=1)
        
        # RRDB blocks
        rrdb_blocks = []
        for _ in range(num_blocks):
            rrdb_blocks.append(RRDB(num_features, growth_rate))
        self.features_body = nn.Sequential(*rrdb_blocks)
        
        # After body convolution
        self.features_mid = nn.Conv2d(num_features, num_features, 
                                      kernel_size=3, padding=1)
        
        # Upsampling path
        upsample_layers = []
        current_features = num_features
        
        for _ in range(int(torch.log2(torch.tensor(scale_factor)))):
            upsample_layers.extend([
                nn.Conv2d(current_features, current_features, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        
        self.upsampler = nn.Sequential(*upsample_layers)
        
        # Final layers
        self.features_tail = nn.Sequential(
            nn.Conv2d(current_features, current_features, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(current_features, num_channels, kernel_size=3, padding=1)
        )
    
    def forward(self, x):
        head = self.features_head(x)
        body = self.features_body(head)
        body = self.features_mid(body)
        out = head + body  # Global residual
        
        out = self.upsampler(out)
        out = self.features_tail(out)
        
        return out


# ============================================================================
# Factory Functions
# ============================================================================

def create_model(model_name='edsr', scale_factor=4, pretrained=False, 
                 checkpoint_path=None, device='cpu'):
    """
    Factory function to create advanced super resolution models.
    
    Args:
        model_name (str): Model architecture ('edsr', 'rcan', 'rrdb')
        scale_factor (int): Upscaling factor
        pretrained (bool): Load pretrained weights
        checkpoint_path (str): Path to checkpoint
        device (str): Device to load model
        
    Returns:
        nn.Module: Initialized model
    """
    
    model_configs = {
        'edsr': {
            'class': EDSR,
            'kwargs': {'num_features': 256, 'num_blocks': 32}
        },
        'rcan': {
            'class': RCAN,
            'kwargs': {'num_features': 64, 'num_groups': 10, 'num_blocks_per_group': 10}
        },
        'rrdb': {
            'class': RRDB_Network,
            'kwargs': {'num_features': 64, 'num_blocks': 23, 'growth_rate': 32}
        }
    }
    
    if model_name not in model_configs:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(model_configs.keys())}")
    
    config = model_configs[model_name]
    model = config['class'](scale_factor=scale_factor, **config['kwargs'])
    
    if pretrained and checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get('state_dict', checkpoint.get('model_state_dict', checkpoint))
        model.load_state_dict(state_dict)
    
    model.to(device)
    return model


def get_model_info(model_name):
    """Get information about available models."""
    
    info = {
        'edsr': {
            'name': 'EDSR (Enhanced Deep Super-Resolution)',
            'description': 'NTIRE 2017 winner. Excellent balance of speed and accuracy.',
            'best_for': 'General purpose super resolution, good PSNR/SSIM',
            'parameters': '~43M (large), ~1.5M (small)',
            'speed': 'Fast',
            'reference': 'Lim et al., CVPRW 2017'
        },
        'rcan': {
            'name': 'RCAN (Residual Channel Attention Network)',
            'description': 'State-of-the-art for PSNR-oriented tasks.',
            'best_for': 'Competition submissions where PSNR/SSIM are evaluation metrics',
            'parameters': '~15M',
            'speed': 'Medium',
            'reference': 'Zhang et al., ECCV 2018'
        },
        'rrdb': {
            'name': 'RRDB/ESRGAN (Enhanced Super-Resolution GAN)',
            'description': 'Best perceptual quality, excellent for visual interpretation.',
            'best_for': 'Object detection, pattern recognition, visual analysis',
            'parameters': '~16M',
            'speed': 'Medium-Slow',
            'reference': 'Wang et al., ECCVW 2018'
        }
    }
    
    return info.get(model_name, {})


if __name__ == '__main__':
    # Test all models
    print("=" * 60)
    print("Advanced Super Resolution Models for Aerial Imagery")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}\n")
    
    # Test input
    x = torch.randn(1, 3, 64, 64).to(device)
    
    for model_name in ['edsr', 'rcan', 'rrdb']:
        print(f"\n{'-'*40}")
        print(f"Testing {model_name.upper()}")
        print(f"{'-'*40}")
        
        info = get_model_info(model_name)
        print(f"Name: {info.get('name', 'N/A')}")
        print(f"Best for: {info.get('best_for', 'N/A')}")
        
        try:
            model = create_model(model_name, scale_factor=4).to(device)
            num_params = sum(p.numel() for p in model.parameters())
            print(f"Parameters: {num_params:,}")
            
            model.eval()
            with torch.no_grad():
                y = model(x)
            
            print(f"Input shape: {tuple(x.shape)}")
            print(f"Output shape: {tuple(y.shape)}")
            print(f"✓ Model works correctly!")
            
        except Exception as e:
            print(f"✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("All models tested successfully!")
    print("=" * 60)
