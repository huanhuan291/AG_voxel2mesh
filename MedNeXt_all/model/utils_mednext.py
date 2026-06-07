import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm(nn.Module):
    """ 
    LayerNorm that supports two data formats: channels_last or channels_first. 
    Using channels_last for compatibility with nn.Linear.
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]
            return x

class MedNeXtBlock(nn.Module):
    """
    Core MedNeXt block for 3D medical images.
    Structure: Depthwise Conv3D -> LayerNorm -> Pointwise Linear (Expansion) -> GELU -> Pointwise Linear (Projection)
    """
    def __init__(self, dim, exp_r=4, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        
        # 1. Depthwise convolution
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        
        # 2. Layer normalization (requires channels_last)
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        
        # 3. Pointwise expansion (Inverted Bottleneck)
        self.pwconv1 = nn.Linear(dim, exp_r * dim)
        self.act = nn.GELU()
        
        # 4. Pointwise projection back to original dimension
        self.pwconv2 = nn.Linear(exp_r * dim, dim)

    def forward(self, x):
        input_tensor = x
        x = self.dwconv(x)
        
        # Permute (N, C, D, H, W) -> (N, D, H, W, C) for LayerNorm and Linear layers
        x = x.permute(0, 2, 3, 4, 1) 
        
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        
        # Permute back (N, D, H, W, C) -> (N, C, D, H, W)
        x = x.permute(0, 4, 1, 2, 3) 
        
        # Residual connection
        x = input_tensor + x
        return x

class MedNeXtLayer(nn.Module):
    """
    A stack of MedNeXtBlocks that acts as a drop-in replacement for UNet layers.
    It automatically handles channel matching via a 1x1x1 Conv3d projection if needed.
    """
    def __init__(self, in_channels, out_channels, depth=2, exp_r=4, kernel_size=7):
        super(MedNeXtLayer, self).__init__()
        
        # Channel projection if in_channels and out_channels do not match
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        
        # Stack multiple MedNeXt blocks based on the depth parameter
        self.blocks = nn.Sequential(*[
            MedNeXtBlock(dim=out_channels, exp_r=exp_r, kernel_size=kernel_size) 
            for _ in range(depth)
        ])
        
    def forward(self, x):
        x = self.proj(x)
        x = self.blocks(x)
        return x