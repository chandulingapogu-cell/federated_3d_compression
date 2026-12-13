import numpy as np
import pytest
import torch
from flcodec.data import SYNTH,load_split,partition
from flcodec.model import Codec3D
from flcodec.codec import load_model,compress,decompress,normalize
from flcodec.metrics import quality
from train import fedavg

torch.set_num_threads(2)
def test_partition():
    x,y=load_split(SYNTH,'train'); parts=partition(y,3,'non-iid',42)
    assert sorted(np.concatenate(parts).tolist())==list(range(len(x)))
    assert all(len(p)==60 for p in parts)
def test_fedavg():
    assert torch.allclose(fedavg([{'w':torch.tensor([1.])},{'w':torch.tensor([5.])}],[1,3])['w'],torch.tensor([4.]))
def test_forward_and_gradient():
    model=Codec3D(); x=torch.rand(1,1,32,32,32); y,z=model(x); assert y.shape==x.shape and z.shape==(1,8,4,4,4); (y-x).square().mean().backward(); assert all(p.grad is not None for p in model.parameters())
def test_round_trip():
    from flcodec.data import ROOT
    model,_=load_model(ROOT/'artifacts'/'synthetic'/'model.pt'); x=np.load(ROOT/'data'/'sample_volume.npy'); blob=compress(model,x); y=decompress(model,blob)
    assert x.shape==y.shape and len(blob)<x.size and np.isfinite(y).all()
    a=normalize(x); padded=np.pad(a,((0,4),)*3,mode='edge');
    with torch.no_grad(): direct=model(torch.tensor(padded)[None,None])[0][0,0,:28,:28,:28].numpy()
    np.testing.assert_allclose(y,direct,atol=1e-6); assert quality(a,y)['psnr_db']>0
    with pytest.raises(ValueError): decompress(model,blob[:-5])
    with pytest.raises(ValueError): decompress(Codec3D(),blob)
def test_multi_patch():
    model=Codec3D(); x=np.random.default_rng(0).random((35,16,33),dtype=np.float32); y=decompress(model,compress(model,x)); assert y.shape==x.shape

def test_bad_input():
    with pytest.raises(ValueError): normalize(np.zeros((2,3)))
    with pytest.raises(ValueError): normalize(np.full((2,3,4),np.nan))
