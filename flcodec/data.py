from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
ROOT=Path(__file__).resolve().parents[1]
SYNTH=ROOT/'data'/'synthetic3d.npz'
REAL=ROOT/'data'/'organmnist3d.npz'
def phantom(rng,style,size=28):
    x,y,z=np.meshgrid(*([np.linspace(-1,1,size)]*3),indexing='ij')
    a=np.full((size,)*3,.025,dtype=np.float32)
    a[(x/.85)**2+(y/.8)**2+(z/.88)**2<1]=.15
    for j in range(3):
        c=rng.uniform(-.35,.35,3); r=rng.uniform(.18,.48,3)
        mask=sum(((t-v)/s)**2 for t,v,s in zip((x,y,z),c,r))<1
        a[mask]=rng.uniform(.35,.85)
    a=a*[.85,1,1.13][style]+rng.normal(0,[.012,.025,.035][style],a.shape)
    return np.rint(np.clip(a,0,1)*255).astype(np.uint8)
def generate(path=SYNTH,seed=42):
    rng=np.random.default_rng(seed); arrays={}
    for split,n in [('train',180),('val',36),('test',36)]:
        sites=np.arange(n)%3; rng.shuffle(sites)
        arrays[split+'_images']=np.stack([phantom(rng,int(s)) for s in sites]); arrays[split+'_labels']=sites[:,None]
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**arrays); np.save(path.parent/'sample_volume.npy',arrays['test_images'][0]); return path
def load_split(path,split):
    with np.load(path,allow_pickle=False) as d: x,y=d[split+'_images'],d[split+'_labels'].reshape(-1)
    if x.ndim!=4 or x.shape[1:]!=(28,28,28) or x.dtype!=np.uint8 or len(x)!=len(y): raise ValueError('Expected uint8 N x 28 x 28 x 28 arrays')
    return x,y
def partition(labels,clients,mode,seed):
    if not 2<=clients<=len(labels): raise ValueError('Need at least two nonempty clients')
    idx=np.random.default_rng(seed).permutation(len(labels))
    if mode=='non-iid': idx=idx[np.argsort(labels[idx],kind='stable')]
    elif mode!='iid': raise ValueError('Unknown partition mode')
    return [a.copy() for a in np.array_split(idx,clients)]
class Volumes(Dataset):
    def __init__(self,images,indices=None): self.images=images; self.indices=np.arange(len(images)) if indices is None else indices
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        x=self.images[self.indices[i]].astype(np.float32)/255
        return torch.from_numpy(np.pad(x,((0,4),(0,4),(0,4)),mode='edge')[None])
