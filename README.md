# PhaseOT — Anonymous AAAI 2027 Reproducibility Package

This repository accompanies an anonymous AAAI 2027 submission.

## Overview

PhaseOT is a phase-aware multivariate time-series forecasting model. It retrieves neighboring temporal-phase hypotheses from a learnable global cycle memory, aligns them with differentiable entropic Sinkhorn transport, and fuses the resolved phase state with local history before forecasting.

**Protocol:** `seq_len=96`, horizons `{96, 192, 336, 720}`, metrics MSE and MAE, AdamW optimizer, early stopping enabled.

**Scope of this repo:** ETTh1 only. Pretrained weights live in `ETTh1_Trained_Paper/`.

## Attribution

This implementation is built upon the publicly available [TimeFilter](https://openreview.net/forum?id=490VcNtjh7) forecasting framework (ICML 2025). PhaseOT-specific modeling, phase-hypothesis alignment, structural optimal transport, and associated evaluation components are included in this repository.

```bibtex
@inproceedings{hu2025timefilter,
  title={TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting},
  author={Yifan Hu and Guibin Zhang and Peiyuan Liu and Disen Lan and Naiqi Li and Dawei Cheng and Tao Dai and Shu-Tao Xia and Shirui Pan},
  booktitle={Forty-second International Conference on Machine Learning},
  year={2025},
  url={https://openreview.net/forum?id=490VcNtjh7}
}
```
`

## Environment setup

```bash
conda env create -f environment.yml
conda activate phaseot-aaai2027
python tools/verify_reproducibility.py --check-environment
```

Reference environment used for paper experiments:

- Python 3.10.18
- PyTorch 2.3.1 (paper notes PyTorch 2.11 / CUDA 12.8 on NVIDIA RTX A6000 48 GB)
- CUDA-capable GPU recommended

Small numerical differences may occur across CUDA/PyTorch versions and deterministic settings.

## Dataset preparation

Place **ETTh1** under `data/` (not redistributed here):

| Dataset | File |
|---------|------|
| ETTh1 | `ETTh1.csv` |

## Evaluate Reproduce (ETTh1 Only)



```bash
bash scripts/evaluate.sh data
```

## Training from scratch (ETTh1)


```bash
bash scripts/train_all.sh
# optional: DATA_ROOT=data GPU=0 SEEDS="2021 7 42"
```
## Third-party licenses

See `LICENSE` and `THIRD_PARTY_NOTICES.md`.

## Reproducibility limitations

- Only ETTh1 is included in this release; other benchmarks were evaluated in the full paper experiments.
- `ETTh1.csv` is not bundled (license restrictions).
- Training from scratch may require substantial GPU time; checkpoint evaluation is the primary reproduction path.
