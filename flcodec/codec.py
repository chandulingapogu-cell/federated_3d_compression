"""Portable lossy codec: quantized int8 latents, zlib, explicit header and model ID."""
import hashlib, json, struct, zlib, itertools, math
import numpy as np
import torch
from .model import Codec3D, PATCH, LATENT, Q
MAGIC=b'FL3D1'; MAX_VOXELS=128**3

def load_model(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=Codec3D(); model.load_state_dict(ck['state_dict']); model.eval()
    return model,ck

def model_id(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def normalize(a):
    a=np.asarray(a)
    if a.ndim!=3 or not a.size or a.size>MAX_VOXELS or max(a.shape)>128 or a.dtype.kind not in 'buif':
        raise ValueError('Expected numeric 3D volume, with each axis 1–128 voxels')
    if not np.isfinite(a).all(): raise ValueError('Volume contains NaN or infinity')
    if a.dtype==np.uint8: return a.astype(np.float32)/255
    a=a.astype(np.float64); lo,hi=float(a.min()),float(a.max())
    if lo>=0 and hi<=1: return a.astype(np.float32)
    if hi==lo: return np.zeros(a.shape,dtype=np.float32)
    if not math.isfinite(hi-lo): raise ValueError('Intensity range too large')
    return ((a-lo)/(hi-lo)).astype(np.float32)

def positions(shape):
    return itertools.product(*(range(0,n,PATCH) for n in shape))

def compress(model,volume):
    a=normalize(volume); shape=a.shape
    padded=np.pad(a,[(0,(-n)%PATCH) for n in shape],mode='edge')
    chunks=[]; device=next(model.parameters()).device; model.eval()
    with torch.inference_mode():
        for i,j,k in positions(shape):
            x=torch.from_numpy(padded[i:i+PATCH,j:j+PATCH,k:k+PATCH].copy())[None,None].to(device)
            chunks.append(torch.round(model.encoder(x)*Q).to(torch.int8).cpu().numpy().tobytes())
    header=json.dumps({'shape':list(shape),'model':model_id(model)},separators=(',',':')).encode()
    return MAGIC+struct.pack('>H',len(header))+header+zlib.compress(b''.join(chunks),9)

def decompress(model,blob):
    if not blob.startswith(MAGIC) or len(blob)<7: raise ValueError('Not an FL3D bitstream')
    n=struct.unpack('>H',blob[5:7])[0]
    if n>1024 or len(blob)<=7+n: raise ValueError('Invalid header size')
    header=json.loads(blob[7:7+n]); shape=header['shape']
    if not isinstance(shape,list) or len(shape)!=3 or any(type(s)!=int or not 1<=s<=128 for s in shape): raise ValueError('Invalid dimensions')
    if header['model']!=model_id(model): raise ValueError('Wrong checkpoint: select the model used for encoding')
    padded=tuple(math.ceil(s/PATCH)*PATCH for s in shape); expected=math.prod(s//PATCH for s in padded)*math.prod(LATENT)
    dec=zlib.decompressobj(); raw=dec.decompress(blob[7+n:],expected+1)
    if len(raw)!=expected or not dec.eof or dec.unused_data or dec.unconsumed_tail: raise ValueError('Invalid payload length')
    latent=np.frombuffer(raw,dtype=np.int8).reshape(-1,*LATENT)
    if np.any(np.abs(latent.astype(np.int16))>Q): raise ValueError('Invalid quantized latent')
    out=np.empty(padded,dtype=np.float32); device=next(model.parameters()).device; model.eval()
    with torch.inference_mode():
        for (i,j,k),z in zip(positions(shape),latent):
            y=model.decoder(torch.from_numpy(z.astype(np.float32)/Q)[None].to(device))[0,0].cpu().numpy()
            out[i:i+PATCH,j:j+PATCH,k:k+PATCH]=y
    return out[:shape[0],:shape[1],:shape[2]].copy()
