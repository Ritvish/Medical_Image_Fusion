import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import csv

from model import DualEncoderFusionNet
from utils import FusionLoss, MetricsCalculator

class CTMRIDataset(Dataset):
    """Dataset for CT-MRI image pairs"""
    def __init__(self, ct_dir, mri_dir, image_ids, transform=None):
        self.ct_dir = ct_dir
        self.mri_dir = mri_dir
        self.image_ids = image_ids
        self.transform = transform
        
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        
        # Load CT and MRI images
        ct_path = os.path.join(self.ct_dir, f"{img_id}.png")
        mri_path = os.path.join(self.mri_dir, f"{img_id}.png")
        
        # Load as grayscale and resize to 256x256
        ct_img = Image.open(ct_path).convert('L').resize((256, 256), Image.BILINEAR)
        mri_img = Image.open(mri_path).convert('L').resize((256, 256), Image.BILINEAR)
        
        # Convert to numpy arrays and normalize to [0,1]
        ct_array = np.array(ct_img) / 255.0
        mri_array = np.array(mri_img) / 255.0
        
        # Convert to torch tensors and add channel dimension
        ct_tensor = torch.FloatTensor(ct_array).unsqueeze(0)  # Shape: [1, 256, 256]
        mri_tensor = torch.FloatTensor(mri_array).unsqueeze(0)
        
        return ct_tensor, mri_tensor, img_id

def get_available_image_ids(ct_dir, mri_dir):
    """Get all available image IDs from the dataset directories"""
    # Get all PNG files from both directories
    ct_files = set([f.replace('.png', '') for f in os.listdir(ct_dir) if f.endswith('.png')])
    mri_files = set([f.replace('.png', '') for f in os.listdir(mri_dir) if f.endswith('.png')])
    
    # Find intersection - only images that exist in both directories
    common_files = ct_files.intersection(mri_files)
    
    return sorted(list(common_files))

def create_data_splits(ct_dir, mri_dir):
    """Create train/val/test splits from real dataset"""
    # Get all available image IDs (filenames without extension)
    valid_ids = get_available_image_ids(ct_dir, mri_dir)
    
    print(f"Found {len(valid_ids)} valid paired images")
    print(f"Sample image IDs: {valid_ids[:5] if len(valid_ids) >= 5 else valid_ids}")
    
    # Split: ~70% train, ~15% val, ~15% test
    n_total = len(valid_ids)
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)
    
    train_ids = valid_ids[:n_train]
    val_ids = valid_ids[n_train:n_train + n_val]
    test_ids = valid_ids[n_train + n_val:]
    
    print(f"Train: {len(train_ids)} images")
    print(f"Val: {len(val_ids)} images") 
    print(f"Test: {len(test_ids)} images")
    print(f"Sample train IDs: {train_ids[:3] if len(train_ids) >= 3 else train_ids}")
    print(f"Sample test IDs: {test_ids[:3] if len(test_ids) >= 3 else test_ids}")
    
    return train_ids, val_ids, test_ids

def visual_alignment_check(ct_dir, mri_dir, num_pairs=3):
    """Visual check of first few pairs for alignment"""
    print("Performing visual alignment check...")
    
    # Get available image IDs
    available_ids = get_available_image_ids(ct_dir, mri_dir)
    num_pairs = min(num_pairs, len(available_ids), 3)  # Limit to max 3 pairs
    
    if num_pairs == 0:
        print("No paired images found for alignment check!")
        return
    
    check_ids = available_ids[:num_pairs]
    
    fig, axes = plt.subplots(2, num_pairs, figsize=(5*num_pairs, 8))
    if num_pairs == 1:
        axes = axes.reshape(2, 1)
    
    for i, img_id in enumerate(check_ids):
        # Load images
        ct_path = os.path.join(ct_dir, f"{img_id}.png")
        mri_path = os.path.join(mri_dir, f"{img_id}.png")
        
        ct_img = Image.open(ct_path).convert('L')
        mri_img = Image.open(mri_path).convert('L')
        
        # Display
        axes[0, i].imshow(ct_img, cmap='gray')
        axes[0, i].set_title(f'CT {img_id}')
        axes[0, i].axis('off')
        
        axes[1, i].imshow(mri_img, cmap='gray')
        axes[1, i].set_title(f'MRI {img_id}')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('/Users/ritvish/Desktop/Major1New/project/results/alignment_check.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Alignment check saved to results/alignment_check.png (checked {num_pairs} pairs)")

def save_sample_fusions(model, val_loader, device, epoch, num_samples=4):
    """Save sample fusion results"""
    model.eval()
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    with torch.no_grad():
        for i, (ct, mri, img_id) in enumerate(val_loader):
            if i >= num_samples:
                break
                
            ct, mri = ct.to(device), mri.to(device)
            fused = model(ct, mri)
            
            # Convert to numpy for display
            ct_np = ct[0, 0].cpu().numpy()
            mri_np = mri[0, 0].cpu().numpy()
            fused_np = fused[0, 0].cpu().numpy()
            
            axes[i, 0].imshow(ct_np, cmap='gray')
            axes[i, 0].set_title(f'CT {img_id[0]}')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(mri_np, cmap='gray')
            axes[i, 1].set_title(f'MRI {img_id[0]}')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(fused_np, cmap='gray')
            axes[i, 2].set_title(f'Fused {img_id[0]}')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'/Users/ritvish/Desktop/Major1New/project/results/samples/epoch_{epoch:03d}_samples.png', 
                dpi=150, bbox_inches='tight')
    plt.close()

def train_model():
    """Main training function"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data directories
    ct_dir = '/Users/ritvish/Desktop/Major1New/CT-MRI/CT'
    mri_dir = '/Users/ritvish/Desktop/Major1New/CT-MRI/MRI'
    
    # Visual alignment check
    visual_alignment_check(ct_dir, mri_dir)
    
    # Create data splits
    train_ids, val_ids, test_ids = create_data_splits(ct_dir, mri_dir)
    
    # Create datasets
    train_dataset = CTMRIDataset(ct_dir, mri_dir, train_ids)
    val_dataset = CTMRIDataset(ct_dir, mri_dir, val_ids)
    
    # Create data loaders
    batch_size = 8  # Reduce to 4 if GPU memory error
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    print(f"Batch size: {batch_size}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Initialize model
    model = DualEncoderFusionNet().to(device)
    
    # Loss function and optimizer
    criterion = FusionLoss(intensity_weight=1.0, gradient_weight=10.0, ssim_weight=100.0)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5, min_lr=1e-7)
    
    # Training parameters
    num_epochs = 50
    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0
    
    # Training history
    train_losses = []
    val_losses = []
    
    print(f"\nStarting training for {num_epochs} epochs...")
    
    for epoch in range(1, num_epochs + 1):
        # Training phase
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{num_epochs} [Train]')
        
        for ct, mri, _ in train_pbar:
            ct, mri = ct.to(device), mri.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            fused = model(ct, mri)
            loss, loss_components = criterion(fused, ct, mri)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch}/{num_epochs} [Val]')
        
        with torch.no_grad():
            for ct, mri, _ in val_pbar:
                ct, mri = ct.to(device), mri.to(device)
                
                fused = model(ct, mri)
                loss, _ = criterion(fused, ct, mri)
                val_loss += loss.item()
                val_pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Print epoch results
        print(f'Epoch {epoch}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.2e}')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'train_loss': avg_train_loss
            }, '/Users/ritvish/Desktop/Major1New/project/checkpoints/best_model.pth')
            patience_counter = 0
            print(f'New best model saved with val_loss: {avg_val_loss:.4f}')
        else:
            patience_counter += 1
        
        # Save sample fusions every 10 epochs
        if epoch % 10 == 0:
            save_sample_fusions(model, val_loader, device, epoch)
            print(f'Sample fusions saved for epoch {epoch}')
        
        # Early stopping
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch} (patience: {patience})')
            break
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss
    }
    
    np.save('/Users/ritvish/Desktop/Major1New/project/checkpoints/training_history.npy', history)
    
    # Plot training curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('/Users/ritvish/Desktop/Major1New/project/results/training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Training history and curves saved.")

if __name__ == "__main__":
    train_model()
