import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mutual_info_score
import cv2

class SobelGradients(torch.nn.Module):
    """Sobel gradient computation"""
    def __init__(self):
        super(SobelGradients, self).__init__()
        
        # Sobel kernels
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        # Reshape for conv2d: [out_channels, in_channels, H, W]
        self.sobel_x = sobel_x.view(1, 1, 3, 3)
        self.sobel_y = sobel_y.view(1, 1, 3, 3)
        
    def forward(self, x):
        if x.device != self.sobel_x.device:
            self.sobel_x = self.sobel_x.to(x.device)
            self.sobel_y = self.sobel_y.to(x.device)
            
        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        gradient = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
        return gradient

def compute_ssim_torch(img1, img2, window_size=11):
    """Compute SSIM using torch tensors"""
    # Convert to numpy for skimage SSIM
    img1_np = img1.detach().cpu().numpy()
    img2_np = img2.detach().cpu().numpy()
    
    ssim_values = []
    for i in range(img1_np.shape[0]):  # batch dimension
        img1_single = img1_np[i, 0]  # Remove channel dimension
        img2_single = img2_np[i, 0]
        
        ssim_val = ssim(img1_single, img2_single, win_size=window_size, data_range=1.0)
        ssim_values.append(ssim_val)
    
    return torch.tensor(np.mean(ssim_values), device=img1.device)

class FusionLoss(torch.nn.Module):
    """Combined loss function for image fusion"""
    def __init__(self, intensity_weight=1.0, gradient_weight=10.0, ssim_weight=100.0):
        super(FusionLoss, self).__init__()
        self.intensity_weight = intensity_weight
        self.gradient_weight = gradient_weight
        self.ssim_weight = ssim_weight
        self.sobel = SobelGradients()
        
    def forward(self, fused, ct, mri):
        # 1. Intensity Loss
        max_intensity = torch.max(ct, mri)
        loss_intensity = F.l1_loss(fused, max_intensity)
        
        # 2. Gradient Loss
        grad_fused = self.sobel(fused)
        grad_ct = self.sobel(ct)
        grad_mri = self.sobel(mri)
        max_grad = torch.max(grad_ct, grad_mri)
        loss_gradient = F.l1_loss(grad_fused, max_grad)
        
        # 3. SSIM Loss
        ssim_ct = compute_ssim_torch(fused, ct)
        ssim_mri = compute_ssim_torch(fused, mri)
        loss_ssim = 2 - (ssim_ct + ssim_mri)
        
        # Total loss
        total_loss = (self.intensity_weight * loss_intensity + 
                     self.gradient_weight * loss_gradient + 
                     self.ssim_weight * loss_ssim)
        
        return total_loss, {
            'intensity': loss_intensity.item(),
            'gradient': loss_gradient.item(),
            'ssim': loss_ssim.item(),
            'ssim_ct': ssim_ct.item(),
            'ssim_mri': ssim_mri.item()
        }

def compute_mutual_information(img1, img2, bins=256):
    """Compute mutual information between two images"""
    # Ensure images are numpy arrays
    if torch.is_tensor(img1):
        img1 = img1.detach().cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.detach().cpu().numpy()
    
    # Flatten and convert to integers for histogram
    img1_flat = (img1.flatten() * (bins - 1)).astype(int)
    img2_flat = (img2.flatten() * (bins - 1)).astype(int)
    
    # Clip values to valid range
    img1_flat = np.clip(img1_flat, 0, bins - 1)
    img2_flat = np.clip(img2_flat, 0, bins - 1)
    
    return mutual_info_score(img1_flat, img2_flat)

def compute_edge_preservation(fused, ct, mri):
    """Compute edge preservation metric"""
    # Convert to numpy if needed
    if torch.is_tensor(fused):
        fused = fused.detach().cpu().numpy()
    if torch.is_tensor(ct):
        ct = ct.detach().cpu().numpy()
    if torch.is_tensor(mri):
        mri = mri.detach().cpu().numpy()
    
    # Compute edges using Sobel
    def get_edges(img):
        if len(img.shape) == 4:  # batch dimension
            img = img[0, 0]  # Remove batch and channel
        elif len(img.shape) == 3:  # channel dimension
            img = img[0]
        
        # Convert to uint8 for OpenCV
        img_uint8 = (img * 255).astype(np.uint8)
        
        sobelx = cv2.Sobel(img_uint8, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(img_uint8, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobelx**2 + sobely**2)
        return edges
    
    edges_fused = get_edges(fused)
    edges_ct = get_edges(ct)
    edges_mri = get_edges(mri)
    
    # Maximum edge information
    edges_max = np.maximum(edges_ct, edges_mri)
    
    # Compute correlation
    correlation = np.corrcoef(edges_fused.flatten(), edges_max.flatten())[0, 1]
    
    return correlation if not np.isnan(correlation) else 0.0

def compute_entropy(img):
    """Compute entropy of an image"""
    if torch.is_tensor(img):
        img = img.detach().cpu().numpy()
    
    if len(img.shape) == 4:  # batch dimension
        img = img[0, 0]  # Remove batch and channel
    elif len(img.shape) == 3:  # channel dimension
        img = img[0]
    
    # Compute histogram
    hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 1))
    hist = hist / hist.sum()  # Normalize
    
    # Remove zero probabilities
    hist = hist[hist > 0]
    
    # Compute entropy
    entropy = -np.sum(hist * np.log2(hist))
    return entropy

def compute_standard_deviation(img):
    """Compute standard deviation of an image"""
    if torch.is_tensor(img):
        img = img.detach().cpu().numpy()
    
    if len(img.shape) == 4:  # batch dimension
        img = img[0, 0]  # Remove batch and channel
    elif len(img.shape) == 3:  # channel dimension
        img = img[0]
    
    return np.std(img)

class MetricsCalculator:
    """Calculate all evaluation metrics"""
    def __init__(self):
        pass
    
    def calculate_metrics(self, fused, ct, mri):
        """Calculate all metrics for a single image pair"""
        # Mutual Information
        mi_ct = compute_mutual_information(fused, ct)
        mi_mri = compute_mutual_information(fused, mri)
        mi_avg = (mi_ct + mi_mri) / 2
        
        # SSIM
        ssim_ct = compute_ssim_torch(fused, ct).item()
        ssim_mri = compute_ssim_torch(fused, mri).item()
        ssim_avg = (ssim_ct + ssim_mri) / 2
        
        # Edge Preservation
        edge_preservation = compute_edge_preservation(fused, ct, mri)
        
        # Standard Deviation
        std_dev = compute_standard_deviation(fused)
        
        # Entropy
        entropy = compute_entropy(fused)
        
        return {
            'MI_CT': mi_ct,
            'MI_MRI': mi_mri,
            'MI_avg': mi_avg,
            'SSIM_CT': ssim_ct,
            'SSIM_MRI': ssim_mri,
            'SSIM_avg': ssim_avg,
            'Edge_Preservation': edge_preservation,
            'Std_Dev': std_dev,
            'Entropy': entropy
        }

if __name__ == "__main__":
    # Test loss function
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy data
    ct = torch.rand(2, 1, 256, 256).to(device)
    mri = torch.rand(2, 1, 256, 256).to(device)
    fused = torch.rand(2, 1, 256, 256).to(device)
    
    # Test loss
    loss_fn = FusionLoss()
    total_loss, loss_dict = loss_fn(fused, ct, mri)
    
    print(f"Total loss: {total_loss.item():.4f}")
    print("Loss components:", loss_dict)
    
    # Test metrics
    metrics_calc = MetricsCalculator()
    metrics = metrics_calc.calculate_metrics(fused, ct, mri)
    
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
