"""
Training script for Super Resolution model
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.models import ESPCN
from src.data import AerialImageDataset, create_dataloader, get_transforms
from src.utils import calculate_psnr, calculate_ssim


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, writer):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(progress_bar):
        lr_images = batch['lr'].to(device)
        hr_images = batch['hr'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        sr_images = model(lr_images)
        
        # Calculate loss
        loss = criterion(sr_images, hr_images)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    
    # Log to tensorboard
    writer.add_scalar('Loss/train', avg_loss, epoch)
    
    return avg_loss


def validate(model, dataloader, criterion, device, epoch, writer):
    """Validate the model."""
    model.eval()
    total_loss = 0
    total_psnr = 0
    total_ssim = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            lr_images = batch['lr'].to(device)
            hr_images = batch['hr'].to(device)
            
            sr_images = model(lr_images)
            
            loss = criterion(sr_images, hr_images)
            total_loss += loss.item()
            
            # Calculate metrics
            psnr = calculate_psnr(sr_images, hr_images)
            ssim = calculate_ssim(sr_images, hr_images)
            
            total_psnr += psnr
            total_ssim += ssim
    
    avg_loss = total_loss / len(dataloader)
    avg_psnr = total_psnr / len(dataloader)
    avg_ssim = total_ssim / len(dataloader)
    
    # Log to tensorboard
    writer.add_scalar('Loss/val', avg_loss, epoch)
    writer.add_scalar('PSNR/val', avg_psnr, epoch)
    writer.add_scalar('SSIM/val', avg_ssim, epoch)
    
    return avg_loss, avg_psnr, avg_ssim


def main(args):
    """Main training function."""
    # Load configuration
    config = load_config(args.config)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(os.path.join(config['output_dir'], 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(config['output_dir'], 'logs'), exist_ok=True)
    
    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(config['output_dir'], 'logs'))
    
    # Create model
    model = ESPCN(
        scale_factor=config['scale_factor'],
        num_channels=config.get('num_channels', 3),
        num_filters=config.get('num_filters', [64, 64, 32])
    ).to(device)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Define loss function (Charbonnier loss for better perceptual quality)
    def charbonnier_loss(sr, hr, eps=1e-6):
        return torch.mean(torch.sqrt((sr - hr) ** 2 + eps))
    
    criterion = charbonnier_loss if config.get('use_charbonnier', True) else nn.MSELoss()
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config.get('weight_decay', 1e-4)
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    # Create datasets
    train_dataset = AerialImageDataset(
        data_dir=config['train_data_dir'],
        scale_factor=config['scale_factor'],
        transform=get_transforms(mode='train', scale_factor=config['scale_factor'])
    )
    
    val_dataset = AerialImageDataset(
        data_dir=config['val_data_dir'],
        scale_factor=config['scale_factor'],
        transform=get_transforms(mode='val', scale_factor=config['scale_factor'])
    )
    
    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config['batch_size'],
        num_workers=config.get('num_workers', 4),
        shuffle=True
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config.get('val_batch_size', config['batch_size']),
        num_workers=config.get('num_workers', 4),
        shuffle=False
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Training loop
    best_psnr = 0
    start_epoch = 1
    
    # Resume from checkpoint if specified
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_psnr = checkpoint.get('best_psnr', 0)
        print(f"Resumed from epoch {start_epoch}")
    
    for epoch in range(start_epoch, config['epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{config['epochs']}")
        print(f"{'='*50}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch, writer)
        print(f"Training Loss: {train_loss:.4f}")
        
        # Validate
        val_loss, val_psnr, val_ssim = validate(model, val_loader, criterion, device, epoch, writer)
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation PSNR: {val_psnr:.2f} dB")
        print(f"Validation SSIM: {val_ssim:.4f}")
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save best model
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            checkpoint_path = os.path.join(config['output_dir'], 'checkpoints', 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_psnr': best_psnr,
                'config': config
            }, checkpoint_path)
            print(f"Saved new best model with PSNR: {best_psnr:.2f} dB")
        
        # Save checkpoint every N epochs
        if epoch % config.get('save_interval', 10) == 0:
            checkpoint_path = os.path.join(config['output_dir'], 'checkpoints', f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_psnr': best_psnr,
                'config': config
            }, checkpoint_path)
    
    writer.close()
    print(f"\nTraining completed! Best PSNR: {best_psnr:.2f} dB")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Super Resolution Model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    main(args)
