"""Simulated hospital-local training and sample-weighted FedAvg."""
import argparse,copy,csv,json,random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from flcodec.model import Codec3D
from flcodec.data import SYNTH,REAL,ROOT,load_split,partition,Volumes
from flcodec.metrics import quality
def fedavg(states,counts):
    if not states or len(states)!=len(counts) or any(n<=0 for n in counts): raise ValueError('Invalid client weights')
    return {k:sum(s[k]*(n/sum(counts)) for s,n in zip(states,counts)) for k in states[0]}
@torch.no_grad()
def validate(model,loader,device):
    model.eval(); results=[]
    for x in loader:
        x=x.to(device); y,_=model(x)
        for a,b in zip(x.cpu().numpy(),y.cpu().numpy()): results.append(quality(a[0,:28,:28,:28],b[0,:28,:28,:28]))
    return {k:float(np.mean([r[k] for r in results])) for k in results[0]}
def main(a):
    if min(a.rounds,a.local_epochs,a.batch_size,a.threads,a.val_limit)<1 or a.lr<=0 or a.rate_weight<0 or a.max_train<0: raise ValueError('Invalid training settings')
    torch.set_num_threads(a.threads); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    path=SYNTH if a.dataset=='synthetic' else REAL
    if not path.exists(): raise SystemExit(f'Missing {path}; run prepare_data.py --dataset {a.dataset}')
    x,labels=load_split(path,'train'); v,_=load_split(path,'val'); rng=np.random.default_rng(a.seed)
    if a.max_train:
        ids=rng.permutation(len(x))[:a.max_train]; x,labels=x[ids],labels[ids]
    v=v[rng.permutation(len(v))[:a.val_limit]]; parts=partition(labels,a.clients,a.partition,a.seed)
    print('Device:',device,'client counts:',[len(p) for p in parts],flush=True)
    model=Codec3D().to(device); out=Path(a.output or ROOT/'artifacts'/a.dataset); out.mkdir(parents=True,exist_ok=True)
    val=DataLoader(Volumes(v),batch_size=a.batch_size); history=[]; best=float('inf')
    for r in range(1,a.rounds+1):
        states=[]; counts=[]; losses=[]
        for i,ids in enumerate(parts):
            local=copy.deepcopy(model); local.train(); opt=torch.optim.Adam(local.parameters(),lr=a.lr)
            loader=DataLoader(Volumes(x,ids),batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed+r*100+i))
            acc=0.; seen=0
            for _ in range(a.local_epochs):
                for b in loader:
                    b=b.to(device); opt.zero_grad(); recon,z=local(b)
                    loss=((recon-b).square()*(1+4*b)).mean()+a.rate_weight*z.abs().mean()
                    loss.backward(); opt.step(); acc+=loss.item()*len(b); seen+=len(b)
            states.append({k:t.detach().cpu().clone() for k,t in local.state_dict().items()}); counts.append(len(ids)); losses.append(acc/seen)
        model.load_state_dict(fedavg(states,counts)); m=validate(model,val,device)
        row={'round':r,'train_loss':float(np.average(losses,weights=counts)),**m}; history.append(row); print(json.dumps(row),flush=True)
        if m['mse']<best:
            best=m['mse']; torch.save({'state_dict':{k:t.cpu().clone() for k,t in model.state_dict().items()},'dataset':a.dataset,'round':r,'config':vars(a)},out/'model.pt')
        with (out/'history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(history)
    print('Best validation checkpoint:',out/'model.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['synthetic','organmnist3d'],default='synthetic'); p.add_argument('--clients',type=int,default=3); p.add_argument('--rounds',type=int,default=12); p.add_argument('--local-epochs',type=int,default=2); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--lr',type=float,default=.002); p.add_argument('--rate-weight',type=float,default=.0005); p.add_argument('--partition',choices=['iid','non-iid'],default='non-iid'); p.add_argument('--max-train',type=int,default=0); p.add_argument('--val-limit',type=int,default=100); p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=2); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--output',default=None); main(p.parse_args())
