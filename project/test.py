import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from model import DualEncoderFusionNet
from utils import MetricsCalculator
from train import CTMRIDataset, create_data_splits

def load_best_model(model_path, device):
    """Load the best trained model"""
    model = DualEncoderFusionNet().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['val_loss']:.4f}")
    
    return model

def generate_fused_images(model, test_loader, device, output_dir):
    """Generate fused images for all test samples"""
    os.makedirs(output_dir, exist_ok=True)
    
    fused_images = []
    ct_images = []
    mri_images = []
    image_ids = []
    
    print("Generating fused images...")
    
    with torch.no_grad():
        for ct, mri, img_id in tqdm(test_loader):
            ct, mri = ct.to(device), mri.to(device)
            
            # Generate fused image
            fused = model(ct, mri)
            
            # Convert to numpy
            ct_np = ct[0, 0].cpu().numpy()
            mri_np = mri[0, 0].cpu().numpy()
            fused_np = fused[0, 0].cpu().numpy()
            
            # Store for metrics calculation
            fused_images.append(fused_np)
            ct_images.append(ct_np)
            mri_images.append(mri_np)
            image_ids.append(img_id[0])
            
            # Save fused image
            fused_pil = Image.fromarray((fused_np * 255).astype(np.uint8))
            fused_pil.save(os.path.join(output_dir, f"fused_{img_id[0]}.png"))
    
    print(f"Saved {len(fused_images)} fused images to {output_dir}")
    
    return fused_images, ct_images, mri_images, image_ids

def calculate_test_metrics(fused_images, ct_images, mri_images, image_ids):
    """Calculate metrics for all test images"""
    metrics_calc = MetricsCalculator()
    all_metrics = []
    
    print("Calculating metrics for test images...")
    
    for i, img_id in enumerate(tqdm(image_ids)):
        # Convert back to torch tensors with proper dimensions
        fused = torch.FloatTensor(fused_images[i]).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        ct = torch.FloatTensor(ct_images[i]).unsqueeze(0).unsqueeze(0)
        mri = torch.FloatTensor(mri_images[i]).unsqueeze(0).unsqueeze(0)
        
        # Calculate metrics
        metrics = metrics_calc.calculate_metrics(fused, ct, mri)
        metrics['Image_ID'] = img_id
        all_metrics.append(metrics)
    
    return all_metrics

def save_metrics_report(all_metrics, output_path):
    """Save metrics to CSV and generate summary report"""
    # Convert to DataFrame
    df = pd.DataFrame(all_metrics)
    
    # Reorder columns
    columns_order = ['Image_ID', 'MI_avg', 'SSIM_avg', 'Edge_Preservation', 'Std_Dev', 'Entropy',
                    'MI_CT', 'MI_MRI', 'SSIM_CT', 'SSIM_MRI']
    df = df[columns_order]
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    # Calculate summary statistics
    summary_stats = df.describe()
    
    # Print summary report
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY (19 images)")
    print("="*60)
    
    metrics_to_show = ['MI_avg', 'SSIM_avg', 'Edge_Preservation', 'Std_Dev', 'Entropy']
    
    for metric in metrics_to_show:
        mean_val = df[metric].mean()
        std_val = df[metric].std()
        min_val = df[metric].min()
        max_val = df[metric].max()
        
        print(f"{metric:20s}: {mean_val:.4f} ± {std_val:.4f} (min: {min_val:.4f}, max: {max_val:.4f})")
    
    print("="*60)
    
    # Check targets
    print("\nTarget Achievement:")
    mi_target = df['MI_avg'].mean() > 0.70
    ssim_target = df['SSIM_avg'].mean() > 0.80
    edge_target = df['Edge_Preservation'].mean() > 0.85
    entropy_target = df['Entropy'].mean() > 6.5
    
    print(f"MI_avg > 0.70:        {'✓ PASS' if mi_target else '✗ FAIL'} ({df['MI_avg'].mean():.4f})")
    print(f"SSIM_avg > 0.80:      {'✓ PASS' if ssim_target else '✗ FAIL'} ({df['SSIM_avg'].mean():.4f})")
    print(f"Edge_Preservation > 0.85: {'✓ PASS' if edge_target else '✗ FAIL'} ({df['Edge_Preservation'].mean():.4f})")
    print(f"Entropy > 6.5:        {'✓ PASS' if entropy_target else '✗ FAIL'} ({df['Entropy'].mean():.4f})")
    
    return df

def create_visual_comparisons(fused_images, ct_images, mri_images, image_ids, output_path, num_samples=5):
    """Create visual comparison grid for best examples"""
    # Sort by average of MI and SSIM for best examples
    scores = []
    for i in range(len(image_ids)):
        fused = torch.FloatTensor(fused_images[i]).unsqueeze(0).unsqueeze(0)
        ct = torch.FloatTensor(ct_images[i]).unsqueeze(0).unsqueeze(0)
        mri = torch.FloatTensor(mri_images[i]).unsqueeze(0).unsqueeze(0)
        
        metrics_calc = MetricsCalculator()
        metrics = metrics_calc.calculate_metrics(fused, ct, mri)
        score = (metrics['MI_avg'] + metrics['SSIM_avg']) / 2
        scores.append((score, i))
    
    # Get top 5 examples
    scores.sort(reverse=True)
    best_indices = [idx for _, idx in scores[:num_samples]]
    
    # Create comparison plot
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(best_indices):
        axes[i, 0].imshow(ct_images[idx], cmap='gray')
        axes[i, 0].set_title(f'CT {image_ids[idx]}')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mri_images[idx], cmap='gray')
        axes[i, 1].set_title(f'MRI {image_ids[idx]}')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(fused_images[idx], cmap='gray')
        axes[i, 2].set_title(f'Fused {image_ids[idx]}')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visual comparisons saved to {output_path}")

def test_model():
    """Main testing function"""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data directories
    ct_dir = '/Users/ritvish/Desktop/Major1New/CT-MRI/CT'
    mri_dir = '/Users/ritvish/Desktop/Major1New/CT-MRI/MRI'
    
    # Create data splits (get test IDs)
    _, _, test_ids = create_data_splits(ct_dir, mri_dir)
    print(f"Testing on {len(test_ids)} images")
    
    # Create test dataset
    test_dataset = CTMRIDataset(ct_dir, mri_dir, test_ids)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    
    # Load best model
    model_path = '/Users/ritvish/Desktop/Major1New/project/checkpoints/best_model.pth'
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please run training first!")
        return
    
    model = load_best_model(model_path, device)
    
    # Generate fused images
    output_dir = '/Users/ritvish/Desktop/Major1New/project/results/fused_images'
    fused_images, ct_images, mri_images, image_ids = generate_fused_images(
        model, test_loader, device, output_dir
    )
    
    # Calculate metrics
    all_metrics = calculate_test_metrics(fused_images, ct_images, mri_images, image_ids)
    
    # Save metrics report
    metrics_csv_path = '/Users/ritvish/Desktop/Major1New/project/results/metrics.csv'
    df_metrics = save_metrics_report(all_metrics, metrics_csv_path)
    
    # Create visual comparisons
    comparison_path = '/Users/ritvish/Desktop/Major1New/project/results/sample_comparisons.png'
    create_visual_comparisons(fused_images, ct_images, mri_images, image_ids, comparison_path)
    
    print(f"\n✓ Testing completed!")
    print(f"✓ Fused images saved to: {output_dir}")
    print(f"✓ Metrics saved to: {metrics_csv_path}")
    print(f"✓ Visual comparisons saved to: {comparison_path}")

if __name__ == "__main__":
    test_model()
