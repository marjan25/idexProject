"""
Quality metrics for Super Resolution evaluation
"""

import torch
import numpy as np


def calculate_psnr(img1, img2, max_value=1.0):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) between two images.
    
    Args:
        img1 (torch.Tensor or np.ndarray): First image
        img2 (torch.Tensor or np.ndarray): Second image
        max_value (float): Maximum possible pixel value
        
    Returns:
        float: PSNR value in dB
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.cpu().numpy()
    
    # Ensure float type
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    
    # Calculate MSE
    mse = np.mean((img1 - img2) ** 2)
    
    if mse == 0:
        return float('inf')
    
    psnr = 20 * np.log10(max_value / np.sqrt(mse))
    return psnr


def calculate_ssim(img1, img2, data_range=1.0):
    """
    Calculate Structural Similarity Index (SSIM) between two images.
    
    Args:
        img1 (torch.Tensor or np.ndarray): First image
        img2 (torch.Tensor or np.ndarray): Second image
        data_range (float): Dynamic range of the images
        
    Returns:
        float: SSIM value (0 to 1, higher is better)
    """
    if isinstance(img1, torch.Tensor):
        img1 = img1.cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.cpu().numpy()
    
    # Ensure float type
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    
    # Handle batch dimension - remove it if present
    if img1.ndim == 4:
        img1 = img1[0]
        img2 = img2[0]
    
    # Convert to grayscale if RGB
    if img1.ndim == 3 and img1.shape[0] == 3:
        img1 = np.mean(img1, axis=0)
        img2 = np.mean(img2, axis=0)
    elif img1.ndim == 3 and img1.shape[-1] == 3:
        img1 = np.mean(img1, axis=-1)
        img2 = np.mean(img2, axis=-1)
    
    # Constants from original SSIM paper
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    
    # Gaussian kernel parameters
    sigma = 1.5
    kernel_size = 11
    
    # Create Gaussian kernel
    ax = np.linspace(-(kernel_size - 1) / 2., (kernel_size - 1) / 2., kernel_size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    kernel = kernel / np.sum(kernel)
    
    # Pad images
    pad = kernel_size // 2
    img1_padded = np.pad(img1, ((pad, pad), (pad, pad)), mode='reflect')
    img2_padded = np.pad(img2, ((pad, pad), (pad, pad)), mode='reflect')
    
    # Calculate local means
    mu1 = _convolve2d(img1_padded, kernel)
    mu2 = _convolve2d(img2_padded, kernel)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    # Calculate variance and covariance
    sigma1_sq = _convolve2d(img1_padded ** 2, kernel) - mu1_sq
    sigma2_sq = _convolve2d(img2_padded ** 2, kernel) - mu2_sq
    sigma12 = _convolve2d(img1_padded * img2_padded, kernel) - mu1_mu2
    
    # Calculate SSIM
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return np.mean(ssim_map)


def _convolve2d(image, kernel):
    """
    2D convolution using numpy.
    
    Args:
        image (np.ndarray): Input image
        kernel (np.ndarray): Convolution kernel
        
    Returns:
        np.ndarray: Convolved image
    """
    from scipy.signal import convolve2d
    return convolve2d(image, kernel, mode='valid')


def calculate_metrics(sr_image, hr_image):
    """
    Calculate both PSNR and SSIM for super resolution results.
    
    Args:
        sr_image (torch.Tensor or np.ndarray): Super-resolved image
        hr_image (torch.Tensor or np.ndarray): Ground truth high-resolution image
        
    Returns:
        dict: Dictionary containing 'psnr' and 'ssim' values
    """
    psnr = calculate_psnr(sr_image, hr_image)
    ssim = calculate_ssim(sr_image, hr_image)
    
    return {
        'psnr': psnr,
        'ssim': ssim
    }
