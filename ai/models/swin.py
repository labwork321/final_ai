import torch
import torch.nn as nn
try:
    import timm
except ImportError:
    # Fallback or prompt to install
    print("Warning: 'timm' library not installed. Swin Transformer will fail.")
    timm = None

class SwinDetector(nn.Module):
    def __init__(self, pretrained=True):
        super(SwinDetector, self).__init__()
        
        if timm is None:
            raise ImportError("Please install timm: pip install timm")
            
        # Using Swin Tiny patch4 window7 224
        # Good balance of speed and accuracy
        self.model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=pretrained, num_classes=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.model(x)
        return self.sigmoid(x)
