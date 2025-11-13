#!/usr/bin/env python3
"""
Quick test script to verify model architecture and data loading
"""

import torch
import os
import sys
from PIL import Image
import numpy as np

# Add project directory to path
sys.path.append('/Users/ritvish/Desktop/Major1New/project')

from model import DualEncoderFusionNet
from utils import FusionLoss, MetricsCalculator

def test_model_architecture():
    """Test model forward pass"""
    print("Testing model architecture...")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model
    model = DualEncoderFusionNet().to(device)
    
    # Test with dummy data
    batch_size = 2
    ct_dummy = torch.randn(batch_size, 1, 256, 256).to(device)
    mri_dummy = torch.randn(batch_size, 1, 256, 256).to(device)
    
    print(f"Input CT shape: {ct_dummy.shape}")
    print(f"Input MRI shape: {mri_dummy.shape}")
    
    # Forward pass
    try:
        with torch.no_grad():
            fused = model(ct_dummy, mri_dummy)
        print(f"Output fused shape: {fused.shape}")
        print("✓ Model forward pass successful!")
    except Exception as e:
        print(f"✗ Model forward pass failed: {e}")
        return False
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return True

def test_loss_function():
    """Test loss function"""
    print("\nTesting loss function...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy data
    ct = torch.rand(2, 1, 256, 256).to(device)
    mri = torch.rand(2, 1, 256, 256).to(device)
    fused = torch.rand(2, 1, 256, 256).to(device)
    
    # Test loss
    try:
        loss_fn = FusionLoss()
        total_loss, loss_components = loss_fn(fused, ct, mri)
        
        print(f"Total loss: {total_loss.item():.4f}")
        print("Loss components:")
        for key, value in loss_components.items():
            print(f"  {key}: {value:.4f}")
        print("✓ Loss function test successful!")
        return True
    except Exception as e:
        print(f"✗ Loss function test failed: {e}")
        return False

def test_metrics():
    """Test metrics calculation"""
    print("\nTesting metrics calculation...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy data
    ct = torch.rand(1, 1, 256, 256).to(device)
    mri = torch.rand(1, 1, 256, 256).to(device)
    fused = torch.rand(1, 1, 256, 256).to(device)
    
    try:
        metrics_calc = MetricsCalculator()
        metrics = metrics_calc.calculate_metrics(fused, ct, mri)
        
        print("Calculated metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
        print("✓ Metrics calculation successful!")
        return True
    except Exception as e:
        print(f"✗ Metrics calculation failed: {e}")
        return False

def test_data_loading():
    """Test data loading from actual dataset"""
    print("\nTesting data loading...")
    
    ct_dir = '/Users/ritvish/Desktop/Major1New/CT-MRI/CT'
    mri_dir = '/Users/ritvish/Desktop/Major1New/CT-MRI/MRI'
    
    # Check if directories exist
    if not os.path.exists(ct_dir):
        print(f"✗ CT directory not found: {ct_dir}")
        return False
    
    if not os.path.exists(mri_dir):
        print(f"✗ MRI directory not found: {mri_dir}")
        return False
    
    # Get actual available image IDs and test first few
    try:
        from train import get_available_image_ids
        available_ids = get_available_image_ids(ct_dir, mri_dir)
        test_ids = available_ids[:3]  # Test first 3 available images
        
        if len(test_ids) == 0:
            print("✗ No paired images found in dataset")
            return False
            
        print(f"Testing with image IDs: {test_ids}")
        
    except Exception as e:
        print(f"✗ Failed to get available image IDs: {e}")
        return False
    
    for img_id in test_ids:
        ct_path = os.path.join(ct_dir, f"{img_id}.png")
        mri_path = os.path.join(mri_dir, f"{img_id}.png")
        
        if not os.path.exists(ct_path):
            print(f"✗ CT image not found: {ct_path}")
            return False
        
        if not os.path.exists(mri_path):
            print(f"✗ MRI image not found: {mri_path}")
            return False
        
        try:
            # Load and process images
            ct_img = Image.open(ct_path).convert('L').resize((256, 256), Image.BILINEAR)
            mri_img = Image.open(mri_path).convert('L').resize((256, 256), Image.BILINEAR)
            
            ct_array = np.array(ct_img) / 255.0
            mri_array = np.array(mri_img) / 255.0
            
            print(f"  Image {img_id}: CT shape {ct_array.shape}, MRI shape {mri_array.shape}")
            print(f"    CT range: [{ct_array.min():.3f}, {ct_array.max():.3f}]")
            print(f"    MRI range: [{mri_array.min():.3f}, {mri_array.max():.3f}]")
            
        except Exception as e:
            print(f"✗ Failed to load image {img_id}: {e}")
            return False
    
    print("✓ Data loading test successful!")
    return True

def main():
    """Run all tests"""
    print("="*60)
    print("CT-MRI FUSION MODEL - ARCHITECTURE TEST")
    print("="*60)
    
    tests = [
        ("Model Architecture", test_model_architecture),
        ("Loss Function", test_loss_function),
        ("Metrics Calculation", test_metrics),
        ("Data Loading", test_data_loading)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'-'*40}")
        print(f"Running: {test_name}")
        print(f"{'-'*40}")
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = 0
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:25s}: {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(results)} tests")
    
    if passed == len(results):
        print("🎉 All tests passed! Ready for training.")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
    
    return passed == len(results)

if __name__ == "__main__":
    main()
