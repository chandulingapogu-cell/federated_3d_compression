import argparse
from pathlib import Path
import numpy as np
import torch
from flcodec.codec import load_model,compress,decompress
from flcodec.data import ROOT
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['compress','decompress']); p.add_argument('input',type=Path); p.add_argument('output',type=Path); p.add_argument('--checkpoint',default=str(ROOT/'artifacts'/'synthetic'/'model.pt')); a=p.parse_args(); torch.set_num_threads(2); model,_=load_model(a.checkpoint)
    if a.action=='compress':
        x=np.load(a.input,allow_pickle=False); blob=compress(model,x); a.output.write_bytes(blob); print(f'{x.size} normalized uint8 bytes -> {len(blob)} bytes; ratio {x.size/len(blob):.2f}:1')
    else:
        y=decompress(model,a.input.read_bytes()); np.save(a.output,y); print('Decoded normalized float32 array:',y.shape)
