"""Residual 3D autoencoder with a coarse-intensity initialization in the latent."""
import torch
from torch import nn
import torch.nn.functional as F
PATCH=32
LATENT=(8,4,4,4)
Q=63
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv3d(1,8,4,2,1),nn.LeakyReLU(.1),nn.Conv3d(8,16,4,2,1),nn.LeakyReLU(.1),nn.Conv3d(16,8,4,2,1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        # Rearrange an 8^3 coarse intensity grid into 8 channels at 4^3.
        b=x.shape[0]; coarse=F.avg_pool3d(x,4)*2-1
        base=coarse.reshape(b,1,4,2,4,2,4,2).permute(0,1,3,5,7,2,4,6).reshape(b,8,4,4,4)
        return (base+.25*torch.tanh(self.net(x))).clamp(-1,1)
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.ConvTranspose3d(8,16,4,2,1),nn.LeakyReLU(.1),nn.ConvTranspose3d(16,8,4,2,1),nn.LeakyReLU(.1),nn.ConvTranspose3d(8,1,4,2,1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,z):
        b=z.shape[0]; coarse=z.reshape(b,1,2,2,2,4,4,4).permute(0,1,5,2,6,3,7,4).reshape(b,1,8,8,8)
        base=F.interpolate((coarse+1)/2,size=(32,32,32),mode='trilinear',align_corners=False)
        return (base+.25*torch.tanh(self.net(z))).clamp(0,1)
class Codec3D(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=Encoder(); self.decoder=Decoder()
    def forward(self,x):
        z=self.encoder(x); hard=torch.round(z*Q)/Q; zq=z+(hard-z).detach()
        return self.decoder(zq),zq
