# Swimming Stroke Recognition Reproduction

This project uses `E:\reasearching\Dataset\motion` for four-class swimming stroke recognition.

## Data

Input columns:

- `Acc_X`, `Acc_Y`, `Acc_Z`
- `Gyr_X`, `Gyr_Y`, `Gyr_Z`

Labels:

- `backstroke_1`
- `breaststroke_4`
- `butterfly_7`
- `frontcrawl_10`

Default preprocessing:

- Sliding window: 50 samples
- Stride: 10 samples
- StandardScaler fitted on the LOSO training subjects only

## Quick Checks

```powershell
cd E:\reasearching\SwimmingStrokeRecognition
.\.env\Scripts\python.exe dataset.py
```

## Train One Model

```powershell
cd E:\reasearching\SwimmingStrokeRecognition
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
.\.env\Scripts\python.exe train.py --model am_dconv_bilstm --test-subject sub_1 --epochs 120
```

## Full LOSO For All Models

```powershell
.\.env\Scripts\python.exe train.py --model all --epochs 120
```

## Evaluate Saved Checkpoints

```powershell
.\.env\Scripts\python.exe test.py
```

## Outputs

- Best weights: `weights/*_best.pt`
- Training history CSV: `logs/history/*.csv`
- Summary table: `logs/summary.csv`
- Confusion matrix CSV/PNG: `logs/confusion_matrix/`
- ROC curves: `logs/roc/`
- Loss and accuracy curves: `logs/curves/`
- TensorBoard logs if enabled: `logs/tensorboard/`

## Note For Windows CUDA Environments

If PyTorch fails with `WinError 1455` or says the page file is too small while loading CUDA DLLs, increase the Windows virtual memory/page file or close GPU-heavy applications, then rerun the same command. The data loading code can be checked without importing CUDA by running `dataset.py`.
