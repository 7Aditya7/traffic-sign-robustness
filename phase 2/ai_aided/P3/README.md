# P3 — Gaussian blur and attention

Phase II (AI-assisted). This investigation focuses on Class 26 (Traffic Signals), using paired clean and Gaussian-blurred images (radius 1). The model is a pretrained ViT; no retraining was performed.

## Run

Use the original Python environment. Install Plotly if needed:

```powershell
python -m pip install plotly
python p3.py analyze
python p3.py followup
python p3_dashboard.py
```

Open http://127.0.0.1:8050 in a browser. Stop with Ctrl+C. The dashboard reads `results/main` directly. No duplicate data or separate visualization notebook is needed.

The original model environment used PyTorch 2.8.0+cu128, transformers 4.57.6 and datasets 4.0.0. Other dependencies are numpy, pandas, matplotlib, Pillow and plotly. Jupyter is needed only for the notebook.

To repeat inference, run `python p3.py prepare`, `python p3.py pilot` and `python p3.py extract`, then run the analysis commands above. Keep the existing `results` folder, especially `results/main/masks`. Do not run `annotate` again. The extraction stage checks the dataset fingerprint and sample identity before replacing the manifest when masks exist. Prefer the saved arrays unless inference needs to be repeated.

## Results

The main sample contains 60 images; 51 were manually annotated (37 exploration, 14 confirmation). The regional plots show individual observations and group means with 95% image bootstrap intervals for n > 1. Single-image groups have no interval. The browser allows exploration of groups, images, regions and all rollout depths. The same colour scale is used for paired heatmaps at each depth.

Corrected images show greater mean symbol enrichment and lower mean background enrichment after blur. Symbol enrichment change is positively associated with logit-margin change (Spearman rho 0.601 and 0.811 in exploration and confirmation). These are descriptive associations, not causal evidence, and are limited to the selected Class 26 sample. Nine images were excluded from semantic analysis due to unclear boundaries. The confirmation subset is small.

The team AI interaction records and reflection should be submitted with the group documentation.
