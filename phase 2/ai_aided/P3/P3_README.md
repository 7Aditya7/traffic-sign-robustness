# P3 – Gaussian blur and attention

Phase II (AI-assisted)

## Research question

How does mild Gaussian blur change spatial attention in Class 26 (Traffic Signals), and how are these changes associated with improved classification?

## Method

Phase I showed that Class 26 accuracy increased from 62.78% to 77.22% at blur radius 1, despite a decrease in overall accuracy. In Phase II, I focused only on Class 26 using the pretrained ViT model. I reproduced predictions for 180 images, extracted paired attention maps for 60 outcome-stratified images and manually annotated 51 of them. The four regions were symbol, border, interior and background. Attention enrichment is the fraction of spatial attention in a region divided by its area fraction. Changes were calculated as blurred minus clean enrichment.

## Main findings

- Improved images had the largest mean final-layer symbol enrichment increase in both subsets (+0.258 and +0.346).
- The improved group also showed the largest mean background enrichment decrease (−0.028 and −0.035).
- Positive symbol redistribution in improved images emerged at deeper rollout depths.
- Symbol enrichment change and Class 26 logit-margin change had positive Spearman correlations (0.601 for exploration, 0.811 for confirmation).
- Attention localization alone did not guarantee correct classification.

These findings apply to the annotated, outcome-stratified Class 26 sample. Nine images were excluded because of annotation difficulties. The confirmation subset was small (14 images), and within-group correlations were uncertain. Attention rollout approximates attention propagation and does not establish causation.

## Running the code

Run from the existing P3 directory. Keep `results/`, including `results/main/masks/`, unchanged if using existing outputs.

```bash
python p3.py prepare
python p3.py pilot
python p3.py extract
python p3.py annotate
python p3.py analyze
python p3.py followup
```

These commands document the full workflow; they do not need to be rerun for the completed submission. The analysis uses saved masks, and the follow-up uses the existing enrichment CSV. See `P3_Phase2_organized.ipynb` for saved outputs.

## AI use

ChatGPT assisted with research planning, implementation, follow-up analysis, interpretation, code formatting and documentation. See the Phase II interaction record and reflection.
