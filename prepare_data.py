import argparse,hashlib,urllib.request
from pathlib import Path
from flcodec.data import SYNTH,REAL,generate,load_split
URL='https://zenodo.org/records/10519652/files/organmnist3d.npz?download=1'
MD5='a0c5a1ff56af4f155c46d46fbb45a2fe'
def download(path=REAL):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.part')
    try:
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest()==MD5: print('Verified existing dataset:',path); return
        print('Downloading official dataset (about 33 MB)...',flush=True)
        req=urllib.request.Request(URL,headers={'User-Agent':'FL3D-educational-project/1.0'})
        with urllib.request.urlopen(req,timeout=90) as r,tmp.open('wb') as f:
            while chunk:=r.read(1024*1024): f.write(chunk)
        if hashlib.md5(tmp.read_bytes()).hexdigest()!=MD5: raise ValueError('Dataset checksum mismatch')
        tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)
    for split in ('train','val','test'): print(split,load_split(path,split)[0].shape)
    print('Saved',path)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['synthetic','organmnist3d'],default='synthetic'); a=p.parse_args()
    if a.dataset=='synthetic': print('Generated',generate())
    else: download()
