
# GTSRB Traffic Sign Robustness Analysis (Phase 1 | P4)

**Model:** [`kelvinandreas/vit-traffic-sign-GTSRB`](https://huggingface.co/kelvinandreas/vit-traffic-sign-GTSRB)  
**Dataset:** [`tanganke/gtsrb`](https://huggingface.co/datasets/tanganke/gtsrb)

In this phase 1 I investigated how a Vision Transformer (ViT) traffic-sign classifier performs on the clean GTSRB test set and under common image corruptions (motion blur, noise, spatter, pixelation, etc.).

The main deliverables of Phase 1 are:

1. A reproducible inference script that generates predictions on clean + corrupted splits.
2. An interactive Dash dashboard that answers:
   - How much does each corruption hurt accuracy?
   - Which sign classes become fragile under corruption?
   - What new confusions appear?
   - Can we trust the model’s confidence scores?
   - Which true→predicted pairs get dramatically worse under a specific corruption?


## Results at a Glance

| Split                | Accuracy | Δ vs Clean |
|----------------------|----------|------------|
| **test** (clean)     | 95.37%   | —          |
| contrast             | 93.35%   | −2.02 pp   |
| jpeg_compression     | 93.24%   | −2.13 pp   |
| motion_blur          | 92.68%   | −2.69 pp   |
| impulse_noise        | 87.07%   | −8.30 pp   |
| spatter              | 86.79%   | −8.58 pp   |
| pixelate             | 86.61%   | −8.76 pp   |
| **gaussian_noise**   | **85.01%** | **−10.36 pp** |

Gaussian noise is the most damaging corruption; contrast and JPEG compression hurt the model the least.

---

## Key Figures

All figures live in the [`figures/`](figures/) folder.

| Figure | Description |
|--------|-------------|
| ![How much corruption hurts](figures/P4/howmuch_corruption_hurts.png) | Accuracy drop of every corruption relative to the clean test set |
| ![Which signs break](figures/P4/which_sign_break.png) | Error-rate heatmap across all classes and corruptions (worst classes on top) |
| ![How corruption changes predictions](figures/P4/how_corruption_changes.png) | Image-level transition matrices (clean → corrupted) |
| ![Confusion network – Gaussian noise](figures/P4/confusion_network_for_gausian_noise.png) | Confusion graph under Gaussian noise |
| ![Confusion network – Spatter](figures/P4/confusion_network_for_splatter.png) | Confusion graph under Spatter |
| ![Confidence reliability](figures/P4/confidence_reliablity.png) | Reliability diagram + confidence histograms |

---

## Repository Structure

```
.
├── run_inference.py          # Generate predictions on all splits
├── dashboard.py              # Interactive analysis dashboard
├── outputs/
│   ├── predictions.parquet   # Full prediction file (required by dashboard)
│   └── run_info.json         # Accuracy summary + metadata
├── figures/                  # Static plots used in this README
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install torch torchvision transformers datasets pandas pyarrow dash plotly scikit-learn pillow tqdm
```

### 2. Run inference (once)

```bash
python run_inference.py
```

This creates `outputs/predictions.parquet` and `outputs/run_info.json`.

Useful flags:

```bash
python run_inference.py --splits test motion_blur gaussian_noise   # only selected splits
python run_inference.py --limit 1000                               # quick test run
python run_inference.py --batch-size 32 --out outputs/my_run.parquet
```

### 3. Launch the dashboard

```bash
python dashboard.py
```

Then open **http://127.0.0.1:8050** in your browser.

If you don’t want to load the original sign images (faster startup):

```bash
python dashboard.py --no-images
```

---

## What the Dashboard Shows

1. **Overview** – Accuracy, Macro-F1, ECE and change vs clean for every split.
2. **Which signs break** – Full error-rate heatmap (class × corruption).
3. **Image-level transitions** – How many images that were correct on clean data become wrong after a corruption (and vice-versa), plus the most confident new failures.
4. **Confusion network** – Interactive graph of sign confusions. You can:
   - Show only *new* errors introduced by the corruption
   - Filter by minimum count / maximum number of arrows
   - Focus on a single class
5. **Confidence analysis** – Reliability diagrams and confidence histograms for correct vs incorrect predictions.
6. **Cross-corruption confusion pairs** – Ranks every true→predicted pair by how much worse it gets under its single worst corruption.
7. **Pair explorer** – Deep-dive into any confusion pair: rate across all corruptions, persistence of the same images, top-5 rank on the clean image, and side-by-side clean/corrupted examples.

---

## Model & Data

- **Model**: Fine-tuned ViT on GTSRB (`kelvinandreas/vit-traffic-sign-GTSRB`)
- **Dataset**: `tanganke/gtsrb` – provides the clean test set plus the following corrupted versions:
  - `contrast`
  - `gaussian_noise`
  - `impulse_noise`
  - `jpeg_compression`
  - `motion_blur`
  - `pixelate`
  - `spatter`
