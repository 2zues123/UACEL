# UACEL

PyTorch implementation of **Utility-Aware Complementary Evidence Learning for Double-Incomplete Multi-View Multi-Label Classification**.

## Requirements & Installation

Tested with Python 3.10+ and PyTorch 2.1+.

```bash
git clone https://github.com/2zues123/UACEL.git
cd UACEL
conda create -n uacel python=3.10 -y
conda activate uacel
pip install -r requirements.txt
```

## Project Structure

```text
UACEL/
├── configs/
│   ├── default.yaml          # Default model and training hyperparameters
│   ├── corel5k.yaml          # Corel5k configuration
│   ├── pascal07.yaml         # Pascal07 configuration
│   ├── iaprtc12.yaml         # IAPRTC12 configuration
│   ├── espgame.yaml          # ESPGame configuration
│   └── mirflickr.yaml        # MIRFlickr configuration
├── uacel/
│   ├── base_anchor.py        # View encoders, shared classifier, and classifier-anchor loss
│   ├── ccrl.py               # Conditional complementary representation learning
│   ├── geocomp.py            # Geometry-guided complementary learning
│   ├── utility.py            # Candidate logits, local utility computation, and allowed action sets
│   ├── policy.py             # Utility-aware sample-label policy and soft execution
│   ├── pipeline.py           # Multi-stage training, internal OOF generation, and evaluation
│   ├── data.py               # Benchmark .mat loader and leakage-free standardization
│   ├── metrics.py            # Multi-label metrics: AP, 1-HL, 1-RL, AUC, 1-OE, 1-Cov
│   └── utils.py              # Seeding, config loading, and result export
├── tests/
│   └── test_uacel.py         # Unit and end-to-end verification tests
├── train.py                  # Training and evaluation CLI
├── evaluate.py               # Frozen-checkpoint test evaluator
└── requirements.txt
```

## Data Preparation

Place the six-view benchmark `.mat` files and predefined missingness mask files under `data/`:

```text
data/
├── corel5k_six_view.mat
├── corel5k_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat
├── pascal07_six_view.mat
├── pascal07_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat
├── iaprtc12_six_view.mat
├── iaprtc12_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat
├── espgame_six_view.mat
├── espgame_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat
├── mirflickr_six_view.mat
└── mirflickr_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat
```

Each dataset `.mat` file contains view feature matrices in `X` and binary targets in `label`. Each mask `.mat` file contains five predefined splits via `folds_data`, `folds_label`, and `folds_sample_index`.

## Quick Verification

Run on synthetic double-incomplete data without downloading external datasets:

```bash
python train.py --synthetic --splits 0 --base-epochs 3 --ccrl-epochs 2 --geocomp-epochs 2 --policy-epochs 3 --output-dir outputs/smoke
```

Run the unit and end-to-end test suite:

```bash
pytest -q
```

## Training & Evaluation

### 50% Double-Incomplete Benchmarks

```bash
python train.py --dataset pascal07 --data-dir data --output-dir outputs/pascal07_50
python train.py --dataset mirflickr --data-dir data --output-dir outputs/mirflickr_50
python train.py --dataset corel5k --data-dir data --output-dir outputs/corel5k_50
python train.py --dataset iaprtc12 --data-dir data --output-dir outputs/iaprtc12_50
python train.py --dataset espgame --data-dir data --output-dir outputs/espgame_50
```

### Complete Observations

```bash
python train.py --dataset pascal07 --data-dir data --complete --output-dir outputs/pascal07_complete
```

### Module Ablations

```bash
# Base without classifier-anchor constraint
python train.py --dataset pascal07 --no-anchor --no-ccrl --no-geocomp --no-utility --output-dir outputs/ablation_base

# Base + Anchor only
python train.py --dataset pascal07 --no-ccrl --no-geocomp --no-utility --output-dir outputs/ablation_anchor

# Without CCRL
python train.py --dataset pascal07 --no-ccrl --output-dir outputs/ablation_wo_ccrl

# Without GeoComp
python train.py --dataset pascal07 --no-geocomp --output-dir outputs/ablation_wo_geocomp

# Without Utility Policy
python train.py --dataset pascal07 --no-utility --output-dir outputs/ablation_wo_utility
```

### Hyperparameter & Missingness Sweeps

```bash
python train.py --dataset pascal07 --lambda-anchor 0.1 --output-dir outputs/sweep_anchor_01
python train.py --dataset pascal07 --gamma 0.5 --output-dir outputs/sweep_gamma_05
python train.py --dataset pascal07 --mask-file pascal07_six_view_MaskRatios_0.3_LabelMaskRatio_0.3_TraindataRatio_0.7.mat --output-dir outputs/sweep_miss_03
```

### Standalone Checkpoint Evaluation

```bash
python evaluate.py --run-dir outputs/pascal07_50 --dataset pascal07 --data-dir data
```

Results are saved to `summary.json` and `summary.csv` inside the specified `--output-dir`.

## License

This project is released under the MIT License. See `LICENSE` for details.
