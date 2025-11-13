import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    """CNN Encoder for CT or MRI images"""
    def __init__(self):
        super(Encoder, self).__init__()
        
        # Encoder layers: Input 256x256x1 -> Output 512x32x32
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)  # 128x128
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)  # 64x64
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)  # 32x32
        
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = F.relu(self.bn4(self.conv4(x)))
        return x

class AttentionFusion(nn.Module):
    """Attention-based fusion module"""
    def __init__(self):
        super(AttentionFusion, self).__init__()
        
        # Fusion layers
        self.conv_fusion = nn.Conv2d(1024, 512, kernel_size=1)
        self.conv_attention = nn.Conv2d(512, 2, kernel_size=1)
        
    def forward(self, ct_feat, mri_feat):
        # Concatenate features: [B, 512, 32, 32] + [B, 512, 32, 32] -> [B, 1024, 32, 32]
        concat_feat = torch.cat([ct_feat, mri_feat], dim=1)
        
        # Generate attention weights
        fusion_feat = F.relu(self.conv_fusion(concat_feat))
        attention_weights = F.softmax(self.conv_attention(fusion_feat), dim=1)
        
        # Apply attention weights
        fused_feat = attention_weights[:, 0:1] * ct_feat + attention_weights[:, 1:2] * mri_feat
        
        return fused_feat

class Decoder(nn.Module):
    """CNN Decoder to generate fused image"""
    def __init__(self):
        super(Decoder, self).__init__()
        
        # Decoder layers: Input 512x32x32 -> Output 1x256x256
        self.deconv1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)  # 64x64
        self.bn1 = nn.BatchNorm2d(256)
        
        self.deconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)  # 128x128
        self.bn2 = nn.BatchNorm2d(128)
        
        self.deconv3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)   # 256x256
        self.bn3 = nn.BatchNorm2d(64)
        
        self.conv_final = nn.Conv2d(64, 1, kernel_size=1)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.deconv1(x)))
        x = F.relu(self.bn2(self.deconv2(x)))
        x = F.relu(self.bn3(self.deconv3(x)))
        x = torch.sigmoid(self.conv_final(x))
        return x

class DualEncoderFusionNet(nn.Module):
    """Complete Dual-Encoder CNN with Attention Fusion"""
    def __init__(self):
        super(DualEncoderFusionNet, self).__init__()
        
        # Two separate encoders for CT and MRI
        self.ct_encoder = Encoder()
        self.mri_encoder = Encoder()
        
        # Attention fusion module
        self.fusion = AttentionFusion()
        
        # Decoder
        self.decoder = Decoder()
        
    def forward(self, ct_image, mri_image):
        # Encode CT and MRI features
        ct_feat = self.ct_encoder(ct_image)
        mri_feat = self.mri_encoder(mri_image)
        
        # Fuse features using attention
        fused_feat = self.fusion(ct_feat, mri_feat)
        
        # Decode to generate fused image
        fused_image = self.decoder(fused_feat)
        
        return fused_image

if __name__ == "__main__":
    # Test model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DualEncoderFusionNet().to(device)
    
    # Test forward pass
    ct_dummy = torch.randn(2, 1, 256, 256).to(device)
    mri_dummy = torch.randn(2, 1, 256, 256).to(device)
    
    fused = model(ct_dummy, mri_dummy)
    print(f"Input CT shape: {ct_dummy.shape}")
    print(f"Input MRI shape: {mri_dummy.shape}")
    print(f"Output fused shape: {fused.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
