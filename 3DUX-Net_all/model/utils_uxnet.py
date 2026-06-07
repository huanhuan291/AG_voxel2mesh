import torch
import torch.nn as nn
import torch.nn.functional as F

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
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

class UXBlock(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=7, padding=3, groups=dim) 
        
        # FIX: Explicitly set data_format to "channels_last" here
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        
        self.pwconv1 = nn.Linear(dim, 4 * dim) 
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), 
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        
        # Channels are moved to the last dimension here
        x = x.permute(0, 2, 3, 4, 1) 
        
        # LayerNorm now correctly processes the last dimension
        x = self.norm(x) 
        
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
            
        # Channels are moved back to the first dimension
        x = x.permute(0, 4, 1, 2, 3) 
        x = input + self.drop_path(x)
        return x

class UXNetLayer(nn.Module):
    def __init__(self, num_channels_in, num_channels_out, stride=1):
        super(UXNetLayer, self).__init__()
        
        self.downsample = nn.Identity()
        if stride != 1 or num_channels_in != num_channels_out:
            self.downsample = nn.Sequential(
                LayerNorm(num_channels_in, eps=1e-6, data_format="channels_first"),
                nn.Conv3d(num_channels_in, num_channels_out, kernel_size=stride, stride=stride)
            )
        
        self.block = UXBlock(dim=num_channels_out)
        
    def forward(self, x):
        x = self.downsample(x)
        x = self.block(x)
        return x