import numpy as np
from skimage.metrics import structural_similarity
def quality(x,y):
    x=np.asarray(x,dtype=np.float32); y=np.asarray(y,dtype=np.float32)
    if x.shape!=y.shape: raise ValueError('Shape mismatch')
    mse=float(np.mean((x-y)**2,dtype=np.float64)); psnr=float(-10*np.log10(max(mse,1e-12)))
    win=min(7,*x.shape); win-=1-win%2
    return {'mse':mse,'psnr_db':psnr,'ssim':float(structural_similarity(x,y,data_range=1.,win_size=win)) if win>=3 else None}
