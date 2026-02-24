import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision.transforms import Normalize

class MobileNetV2Pyramid(nn.Module):
    def __init__(self, out_channels=None):
        super().__init__()
        # Load pretrained MobileNetV2
        # Use weights=MobileNet_V2_Weights.IMAGENET1K_V1 as requested
        self.backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1).features
        
        # Define indices for each scale based on MobileNetV2 structure
        # 1/4 scale: End of stage 2 (Layer 3)
        # 1/8 scale: End of stage 3 (Layer 6)
        # 1/16 scale: End of stage 4 (Layer 13)
        # 1/32 scale: End of stage 5 (Layer 17)
        self.stages_indices = {
            "1/4": 3,
            "1/8": 6,
            "1/16": 13,
            "1/32": 17
        }
        
        # Output channels of MobileNetV2 at each stage
        self.in_channels = {
            "1/4": 24,
            "1/8": 32,
            "1/16": 96,
            "1/32": 320
        }

        # Projection layers if out_channels is specified
        self.out_channels = out_channels
        self.output_dim = out_channels
        if out_channels:
            self.projections = nn.ModuleDict({
                "1/4": nn.Conv2d(self.in_channels["1/4"], out_channels, 1, bias=False),
                "1/8": nn.Conv2d(self.in_channels["1/8"], out_channels, 1, bias=False),
                "1/16": nn.Conv2d(self.in_channels["1/16"], out_channels, 1, bias=False),
                "1/32": nn.Conv2d(self.in_channels["1/32"], out_channels, 1, bias=False)
            })
        
        # ImageNet normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def preprocess(self, x):
        # Assuming x is in [-1, 1] as per original BridgeDepth code, we need to convert to [0, 1] then normalize
        # Or if x is [0, 1], just normalize.
        # BridgeDepth passes (x/255 - 0.5)*2.
        # Let's handle this in forward.
        return (x - self.mean) / self.std

    def forward(self, x):
        # x is expected to be normalized via ImageNet mean/std
        # If the caller handles normalization, we just pass x.
        # But to be safe, let's assume the caller gives us the tensor they were giving before.
        # NO, the caller should be updated to give correct normalization.
        
        features = {}
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i == self.stages_indices["1/4"]:
                features["1/4"] = x
            elif i == self.stages_indices["1/8"]:
                features["1/8"] = x
            elif i == self.stages_indices["1/16"]:
                features["1/16"] = x
            elif i == self.stages_indices["1/32"]:
                features["1/32"] = x
                # Stop after 1/32 if we don't need the rest
                if i == self.stages_indices["1/32"]:
                    break
        
        f4 = features["1/4"]
        f8 = features["1/8"]
        f16 = features["1/16"]
        f32 = features["1/32"]

        if self.out_channels:
            f4 = self.projections["1/4"](f4)
            f8 = self.projections["1/8"](f8)
            f16 = self.projections["1/16"](f16)
            f32 = self.projections["1/32"](f32)
            
        return f4, f8, f16, f32

