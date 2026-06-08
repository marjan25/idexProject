"""
Advanced Inference Engine with Test-Time Augmentation (TTA) and Seamless Tiling.
Optimized for large aerial imagery and competition metrics.
"""
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# Lazy import transforms to avoid dependency issues
def get_transforms():
    try:
        from torchvision import transforms
        return transforms
    except ImportError:
        # Fallback simple transforms if torchvision not available
        class SimpleTransforms:
            @staticmethod
            def ToTensor():
                def transform(img):
                    img_np = np.array(img).astype(np.float32) / 255.0
                    if len(img_np.shape) == 2:
                        img_np = np.stack([img_np]*3, axis=-1)
                    return torch.from_numpy(img_np.transpose(2, 0, 1))
                return transform
            
            @staticmethod
            def ToPILImage():
                def transform(tensor):
                    tensor_np = tensor.cpu().numpy()
                    if tensor_np.ndim == 3:
                        tensor_np = tensor_np.transpose(1, 2, 0)
                    tensor_np = np.clip(tensor_np * 255, 0, 255).astype(np.uint8)
                    return Image.fromarray(tensor_np)
                return transform
        
        return SimpleTransforms

class AdvancedInferencer:
    def __init__(self, model, device='cuda', scale_factor=4):
        self.model = model.to(device).eval()
        self.device = device
        self.scale_factor = scale_factor
        self.transforms = get_transforms()
        self.transform = self.transforms.ToTensor()
        self.untransform = self.transforms.ToPILImage()

    def _augment(self, img_tensor):
        """Generate augmented versions for TTA: original, flips, rotates."""
        augments = [
            img_tensor,
            torch.flip(img_tensor, dims=[-1]),       # Horizontal flip
            torch.flip(img_tensor, dims=[-2]),       # Vertical flip
            torch.rot90(img_tensor, k=1, dims=[-2, -1]), # 90 deg
            torch.rot90(img_tensor, k=2, dims=[-2, -1]), # 180 deg
            torch.rot90(img_tensor, k=3, dims=[-2, -1]), # 270 deg
        ]
        return augments

    def _inverse_augment(self, outputs, img_shape):
        """Reverse augmentations and average results."""
        reversed_outputs = []
        
        # Original
        reversed_outputs.append(outputs[0])
        
        # Horizontal Flip
        reversed_outputs.append(torch.flip(outputs[1], dims=[-1]))
        
        # Vertical Flip
        reversed_outputs.append(torch.flip(outputs[2], dims=[-2]))
        
        # Rotations (inverse rotation)
        reversed_outputs.append(torch.rot90(outputs[3], k=3, dims=[-2, -1]))
        reversed_outputs.append(torch.rot90(outputs[4], k=2, dims=[-2, -1]))
        reversed_outputs.append(torch.rot90(outputs[5], k=1, dims=[-2, -1]))
        
        # Average all predictions
        return torch.stack(reversed_outputs).mean(dim=0)

    def predict_tile(self, tile):
        """Run TTA on a single tile."""
        with torch.no_grad():
            augments = self._augment(tile.unsqueeze(0).to(self.device))
            preds = [self.model(a) for a in augments]
            merged = self._inverse_augment(preds, tile.shape)
            return merged.squeeze(0).cpu()

    def predict_seamless(self, image_path, tile_size=256, overlap=32):
        """
        Process large images using overlapping tiles and weighted blending.
        """
        img = Image.open(image_path).convert('RGB')
        w, h = img.size
        
        # Calculate output dimensions
        out_w, out_h = w * self.scale_factor, h * self.scale_factor
        
        # Initialize output buffer and weight buffer (for blending)
        output_buffer = np.zeros((3, out_h, out_w), dtype=np.float32)
        weight_buffer = np.zeros((out_h, out_w), dtype=np.float32)
        
        # Create cosine window for smooth blending
        def create_window(size):
            x = np.linspace(-np.pi, np.pi, size)
            return 0.5 * (1 + np.cos(x))
        
        print(f"Processing {image_path} ({w}x{h}) with TTA and Seamless Tiling...")
        
        steps_y = range(0, h, tile_size - overlap)
        steps_x = range(0, w, tile_size - overlap)
        
        # Ensure we cover the edges
        if steps_y[-1] + tile_size < h: steps_y = list(steps_y) + [h - tile_size]
        if steps_x[-1] + tile_size < w: steps_x = list(steps_x) + [w - tile_size]

        pbar = tqdm(total=len(steps_y) * len(steps_x), desc="Tiles")

        for y in steps_y:
            for x in steps_x:
                # Extract tile
                tile_img = img.crop((x, y, x + tile_size, y + tile_size))
                
                # Pad if edge tile is smaller than tile_size
                if tile_img.size != (tile_size, tile_size):
                    pad_w = tile_size - tile_img.size[0]
                    pad_h = tile_size - tile_img.size[1]
                    tile_img = Image.new('RGB', (tile_size, tile_size), (0,0,0))
                    tile_img.paste(img.crop((x, y, min(x+tile_size, w), min(y+tile_size, h))), (0,0))

                tensor_tile = self.transform(tile_img)
                
                # Predict with TTA
                pred_tile = self.predict_tile(tensor_tile)
                
                # Convert to numpy
                pred_np = pred_tile.numpy()
                
                # Calculate coordinates in output space
                sy, sx = y * self.scale_factor, x * self.scale_factor
                ey, ex = sy + pred_np.shape[1], sx + pred_np.shape[2]
                
                # Handle edge cropping if padding was added
                actual_h = min(pred_np.shape[1], (min(y+tile_size, h) - y) * self.scale_factor)
                actual_w = min(pred_np.shape[2], (min(x+tile_size, w) - x) * self.scale_factor)
                
                pred_crop = pred_np[:, :actual_h, :actual_w]
                
                # Create weight map for this tile (cosine window)
                win_h = create_window(actual_h)
                win_w = create_window(actual_w)
                weights = np.outer(win_h, win_w)
                
                # Accumulate
                output_buffer[:, sy:sy+actual_h, sx:sx+actual_w] += pred_crop * weights
                weight_buffer[sy:sy+actual_h, sx:sx+actual_w] += weights
                
                pbar.update(1)
        
        pbar.close()
        
        # Normalize by weights to blend seams
        output_buffer /= np.maximum(weight_buffer, 1e-8)
        
        # Clip to valid range
        output_buffer = np.clip(output_buffer, 0, 1)
        
        # Convert to PIL
        result_img = Image.fromarray((output_buffer.transpose(1, 2, 0) * 255).astype(np.uint8))
        
        return result_img
