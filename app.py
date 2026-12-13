import io,json,tempfile
from pathlib import Path
import numpy as np
import streamlit as st
import torch
import matplotlib.pyplot as plt
from flcodec.data import ROOT,SYNTH,REAL,load_split
from flcodec.codec import load_model,normalize,compress,decompress
from flcodec.metrics import quality
st.set_page_config(page_title='FL3D | Medical Compression',page_icon='🧊',layout='wide')
torch.set_num_threads(2)
st.title('FL3D • Federated 3D Medical Image Compression')
st.caption('Research prototype | quantized 3D convolutional autoencoder + FedAvg')
st.warning('Educational lossy codec. Not for diagnostic use. Synthetic-trained model is a demonstration, not a clinically validated model.')
@st.cache_resource
def cached_model(path,mtime): return load_model(path)
@st.cache_data
def samples(path,mtime): return load_split(path,'test')[0]
def npy_bytes(x):
    b=io.BytesIO(); np.save(b,x); return b.getvalue()
checkpoints=sorted((ROOT/'artifacts').glob('*/model.pt'))
if not checkpoints: st.error('No checkpoint. Run train.py first.'); st.stop()
cp=st.sidebar.selectbox('Model checkpoint',checkpoints,format_func=lambda p:str(p.relative_to(ROOT)))
model,ck=cached_model(str(cp),cp.stat().st_mtime_ns)
st.sidebar.write('Training dataset:',ck['dataset']); st.sidebar.write('Best round:',ck['round'])
mode=st.sidebar.radio('Workflow',['Compress & compare','Decode bitstream','Training results'])
if mode=='Training results':
    hist=cp.parent/'history.csv'
    if hist.exists():
        import pandas as pd
        df=pd.read_csv(hist).set_index('round'); st.subheader('Federated training history'); st.dataframe(df); st.line_chart(df[['psnr_db']]); st.line_chart(df[['ssim']]); st.line_chart(df[['mse','train_loss']])
        st.download_button('Download training history',hist.read_bytes(),'history.csv')
    for p in sorted(cp.parent.glob('test_*_summary.json')): st.subheader(p.stem); st.json(json.loads(p.read_text()))
    st.code('python train.py --dataset synthetic --rounds 12 --clients 3\npython evaluate.py --dataset synthetic',language='bash'); st.stop()
if mode=='Decode bitstream':
    f=st.file_uploader('Upload FL3D file',type=['fl3d'])
    if f:
        try:
            y=decompress(model,f.getvalue()); st.success(f'Decoded volume: {y.shape}'); k=st.slider('Slice',0,y.shape[0]-1,y.shape[0]//2) if y.shape[0]>1 else 0; st.image(np.clip(y[k],0,1),clamp=True,width=320); st.download_button('Download reconstructed volume',npy_bytes(y),'reconstructed.npy')
        except Exception as e: st.error(str(e))
    st.stop()
options=['Synthetic test volume']+(['OrganMNIST3D test volume'] if REAL.exists() else [])+['Upload NPY / NIfTI']
source=st.radio('Input source',options,horizontal=True)
try:
    if source=='Upload NPY / NIfTI':
        f=st.file_uploader('Upload 3D .npy, .nii or .nii.gz (max 128 per axis)',type=['npy','nii','gz'])
        if not f: st.info('Upload a numeric 3D volume to start.'); st.stop()
        if f.size>32*1024*1024: raise ValueError('File exceeds 32 MB')
        if f.name.endswith('.npy'): x=np.load(io.BytesIO(f.getvalue()),allow_pickle=False)
        else:
            import nibabel as nib
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/('volume.nii.gz' if f.name.endswith('.gz') else 'volume.nii'); p.write_bytes(f.getvalue()); img=nib.load(str(p))
                if len(img.shape)!=3 or max(img.shape)>128: raise ValueError('Expected 3D NIfTI, max 128 per axis')
                x=img.get_fdata(dtype=np.float32)
    else:
        path=SYNTH if source.startswith('Synthetic') else REAL; xs=samples(str(path),path.stat().st_mtime_ns); i=st.number_input('Test volume index',0,len(xs)-1,0); x=xs[i]
    x=normalize(x); blob=compress(model,x); y=decompress(model,blob); m=quality(x,y)
except Exception as e: st.error(str(e)); st.stop()
ratio=x.size/len(blob); st.subheader('Compression results'); cols=st.columns(5)
for c,(label,val) in zip(cols,[('Compression ratio',f'{ratio:.2f}:1'),('PSNR',f"{m['psnr_db']:.2f} dB"),('SSIM',f"{m['ssim']:.3f}" if m['ssim'] is not None else 'N/A'),('Raw uint8 size',f'{x.size:,} B'),('Bitstream size',f'{len(blob):,} B')]): c.metric(label,val)
st.caption(f'Shape {x.shape} | {8*len(blob)/x.size:.3f} bits/voxel | MSE {m["mse"]:.6f}. Ratio includes bitstream header, excludes shared model weights.')
axis=st.selectbox('Slice axis',[0,1,2]); k=st.slider('Slice index',0,x.shape[axis]-1,x.shape[axis]//2,key=f'slice{axis}') if x.shape[axis]>1 else 0
fig,axes=plt.subplots(1,3,figsize=(10,3.5));
for ax,a,title in zip(axes,[x,y,np.abs(x-y)],['Original (normalized)','Reconstruction','Absolute error']): ax.imshow(np.take(a,k,axis=axis),cmap='magma' if title=='Absolute error' else 'gray',vmin=0,vmax=1); ax.set_title(title); ax.axis('off')
fig.tight_layout(); st.pyplot(fig); plt.close(fig)
c1,c2=st.columns(2); c1.download_button('Download compressed bitstream',blob,'volume.fl3d'); c2.download_button('Download reconstructed NPY',npy_bytes(y),'reconstructed.npy')
st.info('NIfTI intensity scaling, affine and clinical metadata are not preserved; reconstruction is normalized float32. Use the same model checkpoint for decoding.')
