# FL3D — Federated Learning Based on 3D Medical Image Compression

A reproducible educational implementation: simulated cross-hospital FedAvg, residual 3D convolutional autoencoder, quantized latent codec, held-out evaluation, Streamlit application and CLI. No cloud service or API key is required. **Not for diagnosis or clinical storage.**

## 1. Quick start (Windows 10/11)

1. Extract the ZIP into a normal folder (do not run from inside the archive).
2. Install 64-bit Python 3.11 from https://www.python.org/downloads/ (enable Add Python to PATH) and optionally VS Code.
3. Open the extracted `federated_3d_compression` folder in VS Code. Open Terminal > New Terminal.
4. Double-click `setup_windows.bat` and then `run_app.bat`, or use the following PowerShell commands from the project directory. Internet is needed for dependency installation only; the synthetic dataset and trained weights are included. Expect several GB of disk space for PyTorch dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open http://localhost:8501 if your browser does not open automatically. This launches the bundled synthetic-trained model; training is not required for the initial demo. Press Ctrl+C in the terminal to stop. Linux/macOS: create a venv with `python3 -m venv .venv` and use `.venv/bin/python` instead of the Windows executable. On Windows you may install CPU-only PyTorch first (optional): `.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## 2. Streamlit demo

- Select the synthetic checkpoint in the sidebar. Choose **Compress & compare**.
- Select a synthetic test volume or upload an anonymized numeric 3D NPY/NIfTI volume, up to 128 voxels per axis. Browse the three slice axes and slice index.
- Compare original, reconstructed and absolute error images. Inspect PSNR, SSIM, MSE, compression ratio and actual compressed bytes.
- Download `volume.fl3d` and `reconstructed.npy`. Select **Decode bitstream**, upload the FL3D file and use the same checkpoint. The original input is not needed for decoding.
- Select **Training results** to see per-round plots and held-out metrics. Train using the terminal; the UI does not start training jobs. Refresh after training to discover new checkpoints.

## 3. Datasets

| Dataset | Train | Validation | Test | Shape |
|---|---:|---:|---:|---|
| Synthetic phantoms (included) | 180 | 36 | 36 | 28³ |
| OrganMNIST3D (download separately) | 971 | 161 | 610 | 28³ |

The synthetic volumes are generated from ellipsoids, intensity variations and noise, with three simulated acquisition styles. They are not patient data. Regenerate deterministically:

```powershell
.\.venv\Scripts\python.exe prepare_data.py --dataset synthetic
```

Real dataset: OrganMNIST3D from MedMNIST v2, 11 abdominal organ categories derived from CT. It is a preprocessed, low-resolution research benchmark, not full-size clinical CT. The original MedMNIST split is used. The downloader checks the published MD5 checksum. Internet is required; the real dataset is not bundled because download was unavailable in the build environment.

```powershell
.\.venv\Scripts\python.exe prepare_data.py --dataset organmnist3d
```

If download fails, download `organmnist3d.npz` manually from https://zenodo.org/records/10519652 and place it in `data/`. Expected MD5: `a0c5a1ff56af4f155c46d46fbb45a2fe`. Rerun the downloader to verify the file. Follow the dataset's CC BY 4.0 attribution terms and original data terms; see https://medmnist.com/ and https://github.com/MedMNIST/MedMNIST. Dataset reference: Yang et al., *MedMNIST v2*, Scientific Data 10, 41 (2023), https://doi.org/10.1038/s41597-022-01721-8.

## 4. Training

Quick synthetic training (a separate output avoids overwriting the bundled model):

```powershell
.\.venv\Scripts\python.exe train.py --dataset synthetic --clients 3 --rounds 12 --local-epochs 2 --lr 0.001 --output artifacts/my_demo
.\.venv\Scripts\python.exe evaluate.py --dataset synthetic --checkpoint artifacts/my_demo/model.pt
```

Real data training (start small to confirm your setup, then run the full dataset):

```powershell
.\.venv\Scripts\python.exe train.py --dataset organmnist3d --clients 3 --rounds 2 --local-epochs 1 --max-train 90 --val-limit 20 --output artifacts/ct_smoke
.\.venv\Scripts\python.exe train.py --dataset organmnist3d --clients 3 --rounds 30 --local-epochs 2 --lr 0.001
.\.venv\Scripts\python.exe evaluate.py --dataset organmnist3d
```

Defaults use CUDA if available, otherwise CPU. Use `--device cpu` explicitly or `--device cuda` with a compatible CUDA PyTorch installation. Reduce `--batch-size` if memory is limited; increase rounds for experimentation. `--partition iid` randomly distributes volumes; `--partition non-iid` groups by dataset labels (synthetic styles or organ categories), creating a simulated distribution shift. Actual hospital IDs are not available. `--clients 1` is intentionally rejected. Training saves the best validation MSE checkpoint and CSV history. Test data is never used for updates or checkpoint selection. The real dataset training path is provided but not executed in the build environment.

## 5. Architecture and algorithm

```
Client 1: private volume subset -> local model updates --+
Client 2: private volume subset -> local model updates --+--> weighted FedAvg
Client 3: private volume subset -> local model updates --+       |
           <------------- new global weights -------------------+

Volume -> normalization -> pad to 32³ blocks
       -> 3D encoder + coarse intensity latent initialization
       -> 8 × 4 × 4 × 4 latent -> int8 quantization -> zlib -> FL3D file
       -> zlib decode -> dequantization -> 3D decoder -> crop -> reconstruction
```

Input tensors `[B,1,32,32,32]`; encoder channels 1→8→16→8 with stride-2 Conv3d, coarse average-pool residual initialization; decoder reverses with ConvTranspose3d and trilinear coarse reconstruction. Only the latent travels to the decoder. The quantizer uses 127 levels (-63 through 63); straight-through gradients permit training. The objective is intensity-weighted MSE `mean((recon-x)^2*(1+4*x))` plus a small latent L1 regularizer (not an exact entropy model). The FL3D container stores a model fingerprint, shape and entropy-compressed int8 latent. Decoder requires identical weights. All clients start each round from the same global weights, train independently using Adam, and return their weights. The server computes `w_global = sum(n_i*w_i)/sum(n_i)`. This is a single-process simulation, not real secure distributed FL; there is no differential privacy, secure aggregation or network transport.

## 6. Evaluation

```powershell
.\.venv\Scripts\python.exe evaluate.py --dataset synthetic
.\.venv\Scripts\python.exe -m pytest -q
```

PSNR = -10 log10(MSE) on normalized [0,1] values; higher is better. SSIM is volumetric structural similarity; closer to 1 is better. MSE lower is better. Compression ratio = normalized 8-bit raw voxel bytes / actual FL3D bytes (including header); bits/voxel = 8 × FL3D bytes / voxel count. The decoder model weights are shared and excluded from per-volume ratio. These metrics are not accuracy percentages or proof of clinical safety. Refer to `artifacts/synthetic/test_synthetic_summary.json` for measured demo results, not real CT results.

## 7. CLI without Streamlit

```powershell
.\.venv\Scripts\python.exe codec_cli.py compress data/sample_volume.npy sample.fl3d
.\.venv\Scripts\python.exe codec_cli.py decompress sample.fl3d reconstructed.npy
```

Pass `--checkpoint artifacts/organmnist3d/model.pt` to BOTH commands for the real-data model. The codec is lossy and normalizes inputs; arbitrary intensity scales, DICOM/NIfTI affine/spacing, and original metadata are not preserved. Outputs are normalized float32 NPY arrays. Full scans larger than 128 per axis are not supported in this prototype. Patch seams can occur. Do not upload identifiable patient data.

## 8. Files

- `app.py` — local Streamlit interface
- `prepare_data.py` — dataset generation/download
- `train.py` — client training, aggregation, validation and checkpoints
- `evaluate.py` — actual bitstream test metrics and CSV export
- `codec_cli.py` — command-line compressor/decompressor
- `flcodec/` — model, data, codec and metrics modules
- `data/` — synthetic dataset and sample volume
- `artifacts/synthetic/` — trained model, round history and held-out results
- `tests/` — automated tests
- `setup_windows.bat`, `run_app.bat` — Windows setup and launch

## 9. Troubleshooting

- `py` not found: install Python 3.11 and reopen terminal. Alternatively use `python -m venv .venv` with a supported Python version (3.11 or 3.12 recommended).
- `ModuleNotFoundError`: install requirements using the exact venv executable above, not a different Python.
- PowerShell execution policy: no activation is required; use the direct `.venv` Python path shown above.
- Port already used: append `--server.port 8502` to the launch command.
- Wrong checkpoint: choose the model that originally produced the bitstream; keep that checkpoint before retraining.
- Real dataset unavailable: use the included synthetic demo and retry the official download later.
- Poor CT reconstruction: train on the real dataset; synthetic-only weights are not valid evidence of CT performance.

## 10. Scope and verification

This package is an educational baseline, not a reproduction of a particular published method or a production medical device. Source code, bundled synthetic data, training, evaluation and codec tests are provided. The Streamlit package was not installed in the build environment, so the browser UI could not be launched there; its Python syntax is checked. Real dataset download and real-data training require execution on your machine. No real-data results are claimed. See `VERIFICATION.txt` for executed checks.
