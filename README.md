# Everest Intelligence — Beyond Accuracy

AI & Visualization, JKU Linz

## Project overview

We investigate how a pretrained Vision Transformer recognises traffic signs and why its predictions change when images are corrupted. Our goal is to understand systematic errors and internal model behaviour rather than evaluate accuracy alone.

- **Task:** Traffic sign image classification (43 classes).
- **Model:** [`kelvinandreas/vit-traffic-sign-GTSRB`](https://github.com/7Aditya7/traffic-sign-robustness/blob/main/phase%201/human_only/README.md), a pretrained Vision Transformer (ViT).
- **Dataset:** [`tanganke/gtsrb`](https://huggingface.co/datasets/tanganke/gtsrb), the German Traffic Sign Recognition Benchmark (GTSRB). The test split contains 12,630 images. We also use corrupted splits and a controlled Gaussian blur experiment.

## Team and responsibilities

| Member | Student | Phase I | Phase II |
|---|---|---|---|
| P1 | Rudra Prasad Dhungana | Confusion patterns | Layer-wise representations and local error diagnosis |
| P2 | Sandesh Ghimire | Confidence and high-confidence errors | Semantic representation similarity |
| P3 | Aditya Khadka | Gaussian blur and class-specific robustness | Attention rollout and semantic region enrichment |
| P4 | Aaditya Jha | [Corruption dashboard and sink classes](https://github.com/7Aditya7/traffic-sign-robustness/blob/main/phase%201/human_only/README.md) | [Contrastive Integrated Gradients and patch replacement](https://github.com/7Aditya7/traffic-sign-robustness/blob/main/phase%202/ai_aided/P4/README.md) |

Pair A (P1 and P2) was AI-assisted in Phase I and designated human-only in Phase II. Pair B (P3 and P4) was human-only in Phase I and AI-assisted in Phase II. The [final reflection](ai_reflection_final.md) describes the actual AI usage, including P2's reported assistance during Phase II.

## Research questions

1. How do image corruptions affect traffic sign predictions, confidence and class-specific errors?
2. How are classification errors related to the model's internal representations?
3. How do spatial attention and feature attribution relate to the error patterns observed in Phase I?

## Phase I — Model behaviour

We treat the model as a black box and compare its predictions on clean and corrupted images.

- **P1:** Confusion slope charts and prediction transitions reveal systematic errors, including Ahead only signs being classified as Speed Limit 60 under noise.
- **P2:** Confidence distributions and error exploration show that incorrect predictions can remain highly confident under corruption.
- **P3:** Across eight Gaussian blur conditions (including the clean baseline), mild blur at radius 1 reduces overall accuracy from 95.38% to 88.67% but improves Traffic Signals (Class 26) from 62.78% to 77.22%.
- **P4:** An interactive dashboard compares eight image conditions. Confusion networks reveal that errors can concentrate in particular predicted classes, including Speed Limit 60 under Gaussian noise and Roundabout under spatter.

## Phase II — Internal model behaviour

We follow up on the Phase I observations using internal representations, attention and gradients.

- **P1:** Layer-wise nearest-neighbour analysis, class-centre similarity, projections and local attention/saliency comparisons investigate how representations develop and relate to wrong-class predictions.
- **P2:** CLS representation similarity and centroid analysis show that related traffic sign classes tend to have similar representations. All nine high-confidence errors in the confirmation subset were closer to their predicted class centroid than their true class centroid.
- **P3:** Paired clean/blurred attention maps and semantic region enrichment investigate the unexpected Class 26 improvement. Of 60 selected images, 51 have reliable manual masks (37 exploration, 14 confirmation). Improved predictions show stronger symbol enrichment on average. Changes in symbol enrichment and correct-class logit margin are positively correlated in both subsets.
- **P4:** Contrastive Integrated Gradients and patch replacement investigate two sink-class errors. The main experiment uses 38 Gaussian-noise and 48 spatter images. At 25% black patch replacement, top-attribution patches reduce the incorrect class preference more than random patches in both groups.

These findings are complementary. Representation similarity and attention enrichment are descriptive associations, while patch replacement measures sensitivity to a specific intervention. None provides a complete causal explanation of the model's reasoning.

## Repository structure

| Phase | Pair / member | Code and results |
|---|---|---|
| I | A / P1 (AI-assisted) | [`inference.ipynb`](phase%201/ai_aided/P1/notebook/inference.ipynb), [`confusion_analysis.ipynb`](phase%201/ai_aided/P1/notebook/confusion_analysis.ipynb), [figures](phase%201/ai_aided/P1/figures/) |
| I | A / P2 (AI-assisted) | [`p2_confidence_exploration.ipynb`](phase%201/ai_aided/P2/notebooks/p2_confidence_exploration.ipynb), [figures](phase%201/ai_aided/P2/figures_P2/), [prediction caches](phase%201/ai_aided/P2/predictions_files/) |
| I | B / P3 (human-only) | [`P3.ipynb`](phase%201/human_only/notebooks/P3/P3.ipynb), [results](phase%201/human_only/notebooks/P3/p3_full_results/) |
| I | B / P4 (human-only) | [inference and dashboard scripts](phase%201/human_only/notebooks/p4/), [figures](phase%201/human_only/figures/P4/) |
| II | A / P1 (designated human-only) | [`phase2_representations.ipynb`](phase%202/human_only/P1/phase2_representations.ipynb), [`phase2_local_diagnosis.ipynb`](phase%202/human_only/P1/phase2_local_diagnosis.ipynb), [results](phase%202/human_only/P1/results/) |
| II | A / P2 (designated human-only) | [`P2_semantic_representation.ipynb`](phase%202/human_only/P2/P2_semantic_representation.ipynb), [figures](phase%202/human_only/P2/figures/), [results](phase%202/human_only/P2/results/) |
| II | B / P3 (AI-assisted) | [`P3_Phase2.ipynb`](phase%202/ai_aided/P3/P3_Phase2.ipynb), [`p3.py`](phase%202/ai_aided/P3/p3.py), [`p3_dashboard.py`](phase%202/ai_aided/P3/p3_dashboard.py), [main results](phase%202/ai_aided/P3/results/main/) |
| II | B / P4 (AI-assisted) | [`P4_sink_investigation.ipynb`](phase%202/ai_aided/P4/P4_sink_investigation.ipynb), [main results](phase%202/ai_aided/P4/p4_sink_results/MAIN/), [run configuration](phase%202/ai_aided/P4/p4_sink_results/run_config_MAIN.json) |

## Running the project

Install the dependencies in a Python virtual environment:

```bash
python -m pip install -r requirements.txt
python -m pip install pyarrow ipywidgets tqdm
python -m jupyter lab
```

Open notebooks from their own directories, since many use relative paths. Model or dataset downloads may require internet access; full inference and attribution extraction can be computationally expensive.

Some notebooks were developed in different environments. P1 uses local model/data paths and needs the corresponding prediction/feature artifacts or regenerated results. P2's Phase I notebook imports a `shared` package that is not present in the current archive, although saved prediction caches and outputs are available. These parts need their original setup files before a clean rerun. P4's recorded main experiment used Transformers 5.20.2 and Datasets 5.2.0; the root requirements specify older major versions. Use a separate compatible environment for reproducing that recorded run and consult its saved configuration.

### Phase I — P4 dashboard

From the repository root:

```bash
cd "phase 1/human_only/notebooks/p4"
python "dashboard .py" --predictions outputs/predictions.parquet --port 8050
```

Open `http://127.0.0.1:8050`. Add `--no-images` if image downloads are not available. The saved prediction table is included.

### Phase II — P3 attention dashboard and analysis

From the repository root:

```bash
cd "phase 2/ai_aided/P3"
python p3_dashboard.py --port 8051
```

Open `http://127.0.0.1:8051`. The dashboard uses the saved attention arrays, masks and result tables. To reproduce the analysis from the existing artifacts without new model inference:

```bash
python p3.py analyze
python p3.py followup
```

The notebook is also configured to reuse the existing arrays and masks by default. See `results/main/analysis/` for the generated plots and tables.

### Phase II — P4 sink analysis

Open `phase 2/ai_aided/P4/P4_sink_investigation.ipynb` from its own directory. The Phase I prediction table is included at `outputs/predictions.parquet`. The notebook defaults to the full main experiment (`PILOT = False`). The `p4_sink_results/MAIN/` directory contains the reportable results, diagnostics and figures; the pilot is not used as final evidence.

## AI interaction records and reflections

- [Phase I interaction logs](ai-interactions/phase1/)
- [Phase II interaction logs](ai-interactions/phase2/)
- [Midpoint reflection](ai_reflection_midpoint.md)
- [Final reflection](ai_reflection_final.md)

The Phase II interaction directory currently contains P3's log; P4's own interaction record still needs to be added.  

