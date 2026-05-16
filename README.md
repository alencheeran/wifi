# SentinelFi — WiFi CSI-Based Human Sensing

**Transformer-based human activity recognition and person identification using WiFi Channel State Information (CSI) signals.**

SentinelFi is a dual-layer RF sensing system that passively identifies **WHO** a person is and **WHAT** activity they are performing — using only standard WiFi signals, no cameras or wearables required.

## Architecture

```
WiFi CSI Signal (342 × 2000)
        │
        ▼
 Preprocessing (Binning + Normalization)
        │
        ▼
 Patch Tokenization (19 tokens × 900D)
        │
    ┌───┴───┐
    ▼       ▼
  WHAT     WHO
 Layer    Layer
    │       │
    ▼       ▼
 Activity  Person
 (6 cls)  (14 IDs)
 94.70%   93.04%
```

## Results

| Layer | Task | Model | Test Accuracy |
|-------|------|-------|---------------|
| **WHAT** | Activity Recognition | CSI Transformer Encoder | **94.70%** |
| **WHO** | Person Identification | CSI Transformer + ArcFace | **93.04%** |
| **Combined** | Dual Inference | SentinelFi Engine | **11ms/sample** |

### Activity Classes (WHAT)
`box` · `circle` · `clean` · `fall` · `run` · `walk`

### Per-Class Activity Accuracy
| Class | Accuracy |
|-------|----------|
| box | 97.7% |
| circle | 95.5% |
| clean | 97.7% |
| fall | **100.0%** |
| run | 97.7% |
| walk | 79.5% |

### Person Identification (WHO)
- 14 unique persons identified from WiFi CSI alone
- 5 persons at **100% accuracy** (004, 007, 011, 013, 015)
- ArcFace embedding separation gap: **0.96**

## Project Structure

```
SentinelFi/
├── train_har_model.py          # WHAT layer training pipeline
├── train_humanid_model.py      # WHO layer training pipeline (ArcFace)
├── sentinelfi_inference.py     # Combined inference engine
├── csi_heatmap.py              # CSI visualization utilities
├── verify_dataset.py           # HAR dataset verification
├── verify_humanid.py           # HumanID dataset verification
├── model_output/               # Saved models, configs, plots
│   ├── config.json
│   ├── whofi_config.json
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── whofi_training_curves.png
│   ├── whofi_confusion_matrix.png
│   └── whofi_embedding_similarity.png
└── .gitignore
```

## Quick Start

### Prerequisites
```bash
pip install torch scipy numpy matplotlib einops
```

### Train WHAT Layer (Activity Recognition)
```bash
python train_har_model.py
```

### Train WHO Layer (Person Identification)
```bash
python train_humanid_model.py
```

### Run Combined Inference
```bash
# Demo on test samples
python sentinelfi_inference.py

# Single file inference
python sentinelfi_inference.py --sample path/to/csi_file.mat
```

### Programmatic API
```python
from sentinelfi_inference import SentinelFiEngine, load_csi_file

engine = SentinelFiEngine()
csi = load_csi_file("sample.mat")
result = engine.predict(csi)

print(f"Person {result['person_id']} is {result['activity']}")
# → Person 009 is RUN (97.7% identity / 99.8% activity)
```

## Datasets

This project uses the **NTU-Fi** public datasets:

| Dataset | Task | Samples | Format |
|---------|------|---------|--------|
| NTU-Fi-HAR | Activity Recognition | 1,200 | .mat (342 × 2000) |
| NTU-Fi-HumanID | Person Identification | 840 | .mat (342 × 2000) |

> **Note:** Dataset files are not included in this repository due to size. Download from the [NTU-Fi project page](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark).

## Technical Details

- **Input**: WiFi CSI amplitude matrices (342 subcarriers × 2000 time steps)
- **Tokenization**: Subcarriers split into 19 patches of 18, combined with 50 time bins
- **Encoder**: 4-layer Transformer with 4 attention heads, 128-dim embeddings
- **WHO Loss**: ArcFace angular margin (s=30, m=0.3) + label smoothing
- **WHAT Loss**: Cross-entropy with cosine annealing scheduler
- **Augmentation** (WHO): Time shift, Gaussian noise, subcarrier masking, time scaling

## Built With

- PyTorch
- SenseFi Benchmark (reference architectures)
- WhoFi (Transformer design inspiration)

## License

This project is for research and educational purposes.
