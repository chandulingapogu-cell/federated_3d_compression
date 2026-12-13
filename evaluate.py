"""Evaluate actual encoded bitstream on unseen test data."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from flcodec.data import ROOT,SYNTH,REAL,load_split
from flcodec.codec import load_model,compress,decompress,normalize
from flcodec.metrics import quality

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['synthetic','organmnist3d'],default='synthetic'); p.add_argument('--checkpoint'); p.add_argument('--limit',type=int,default=0); a=p.parse_args()
    torch.set_num_threads(2); path=Path(a.checkpoint or ROOT/'artifacts'/a.dataset/'model.pt'); model,ck=load_model(path)
    if ck['dataset']!=a.dataset: print('WARNING: evaluating across datasets; model was trained on',ck['dataset'])
    images,_=load_split(SYNTH if a.dataset=='synthetic' else REAL,'test'); rows=[]
    for i,x in enumerate(images[:a.limit or None]):
        blob=compress(model,x); y=decompress(model,blob); rows.append({'sample':i,**quality(normalize(x),y),'raw_bytes':x.size,'compressed_bytes':len(blob),'ratio':x.size/len(blob),'bits_per_voxel':8*len(blob)/x.size})
    if not rows: raise ValueError('No samples')
    summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='sample'}; summary.update(samples=len(rows),training_dataset=ck['dataset'],evaluation_dataset=a.dataset,checkpoint_round=ck['round']); print(json.dumps(summary,indent=2))
    out=path.parent; (out/f'test_{a.dataset}_summary.json').write_text(json.dumps(summary,indent=2));
    with (out/f'test_{a.dataset}_samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
