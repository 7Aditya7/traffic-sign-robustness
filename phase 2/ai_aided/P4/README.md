# Phase 2 — Explaining Sink-Class Misclassification in a Vision Transformer

**Project:** Beyond Accuracy: Understanding Vision Transformer Behavior in Traffic Sign Recognition  
**Model:** [`kelvinandreas/vit-traffic-sign-GTSRB`](https://huggingface.co/kelvinandreas/vit-traffic-sign-GTSRB)  
**Dataset:** [`tanganke/gtsrb`](https://huggingface.co/datasets/tanganke/gtsrb)  
**Status:** Main experiment (class-balanced sampling, corrected from pilot)

This phase investigates *why* the model concentrates errors on particular “sink” classes under image corruption, using contrastive Integrated Gradients (IG) and controlled patch-deletion experiments.

---

## Research Question

**For images misclassified as a selected sink class, do the highest positively attributed patches reduce the sink-versus-true-class logit margin more than equally sized random patches when those regions are replaced?**

### Secondary questions
1. Does the result differ between the selected corruption/sink pairs?
2. Does the conclusion depend on the replacement baseline (black vs blurred)?
3. Do highly ranked patches change the final predicted class, or only reduce the sink margin?
4. Are attribution maps associated with local image texture? (exploratory)

### Hypotheses (tested, not assumed)
- **H1:** Top-positive IG patches produce a larger reduction in the original sink–true margin than random patches.
- **H2:** The direction of the effect is reasonably stable across black and blurred replacements.
- **H3:** Effects may differ between corruption/sink pairs; no shared mechanism is assumed a priori.

A null, negative, or mixed result is a valid scientific outcome.

---

## Sink Classes Selected for Investigation

From the Phase-1 prediction file we ranked classes by how many *distinct* true classes they attract under each corruption:

| Corruption       | Sink Class | Distinct true classes | Errors attracted | Share of all errors |
|------------------|------------|-----------------------|------------------|---------------------|
| gaussian_noise   | **3**      | 21                    | 456              | 24.1%               |
| spatter          | **40**     | 19                    | 646              | 38.7%               |

These two pairs were taken forward into the main IG + deletion experiment.

---

## Method Summary

1. Confirm the model predicts the designated sink and the ground-truth label differs.
2. Define a **fixed contrastive score**:  
   \( F(x) = z_{\text{sink}}(x) - z_{\text{true}}(x) \)
3. Compute **signed** Integrated Gradients of \( F \) w.r.t. a black-image baseline.
4. Aggregate attributions on a **14×14 patch grid** and rank patches from most positive to most negative.
5. Delete the same fraction of patches under three strategies:
   - Top-positive IG
   - Bottom-ranked IG
   - Repeated random selection (averaged within each image)
6. Measure the change in the *same fixed margin* and record the new top-1 prediction.
7. Repeat the entire deletion comparison with both **black** and **blurred** replacement baselines.
8. Bootstrap confidence intervals by resampling **images** (not random-mask repeats).

**Critical sampling fix:** class-stratified selection is used so that low-numbered true classes cannot dominate the sample (the previous pilot’s `head(N)` bias is removed).

---

## Main Results (Primary Outcome)

Primary comparison reported at **25% deletion** (black replacement):

| Corruption / Sink | n images | Mean Δ margin (Top-IG) | Mean Δ margin (Random) | Paired difference | 95% CI          | Effect |
|-------------------|----------|------------------------|------------------------|-------------------|-----------------|--------|
| gaussian_noise → 3 | 38      | +6.15                  | +0.21                  | **+5.95**         | [5.00, 6.97]    | CI above zero |
| spatter → 40       | 48      | +7.91                  | −0.89                  | **+8.79**         | [7.80, 9.81]    | CI above zero |

- Top-positive IG patches consistently reduce the original sink-versus-true margin far more than random patches of the same size.
- The effect remains in the same direction under the blurred replacement baseline.
- Bottom-ranked (most negative) patches often *increase* the margin, consistent with the ranking.

After deleting the top-IG patches, the true class becomes top-1 in roughly 30–46% of cases, while the sink class remains top-1 in only ~4–5% of cases.

---

## Key Figures

All figures live inside the [`p4_sink_results/`](p4_sink_results/) folder (same structure as the released zip).

### Deletion curves
| Figure | Description |
|--------|-------------|
| ![Gaussian noise – black](p4_sink_results/MAIN/deletion_curve_gaussian_noise_sink3_black.png) | Margin drop vs. fraction deleted (gaussian_noise → sink 3, black) |
| ![Gaussian noise – blur](p4_sink_results/MAIN/deletion_curve_gaussian_noise_sink3_blur.png) | Same comparison with blurred replacement |
| ![Spatter – black](p4_sink_results/MAIN/deletion_curve_spatter_sink40_black.png) | Margin drop vs. fraction deleted (spatter → sink 40, black) |
| ![Spatter – blur](p4_sink_results/MAIN/deletion_curve_spatter_sink40_blur.png) | Same comparison with blurred replacement |

### Representative cases & diagnostics
| Figure | Description |
|--------|-------------|
| ![Rep case gaussian](p4_sink_results/MAIN/rep_case_gaussian_noise_sink3_idx808.png) | Example image + attribution map + deletion effect (gaussian_noise, sink 3) |
| ![Rep case spatter](p4_sink_results/MAIN/rep_case_spatter_sink40_idx11632.png) | Example image + attribution map + deletion effect (spatter, sink 40) |
| ![IG step sensitivity](p4_sink_results/MAIN/ig_step_sensitivity.png) | Sensitivity of attributions to number of IG steps |

---

## Repository / Output Layout
