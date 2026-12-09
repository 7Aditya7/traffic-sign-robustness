# P3 AI Interaction Log – Gaussian Blur and Attention

**Who:** Aditya Khadka (K12542755)  
**Phase:** II – AI-assisted  
**Notebook:** `P3_Phase2_organized.ipynb`  
**Model / data:** `kelvinandreas/vit-traffic-sign-GTSRB` on `tanganke/gtsrb`

The prompts below are summarized from the available discussions unless marked as a direct quote. The final implementation and saved results were checked against the project files.

## Summary: Failure Patterns & Best Practices

### Failure patterns

- **Scope too broad:** The initial annotation plan covered several traffic sign classes. This would have required substantial manual work without directly answering the question about Class 26.
- **Annotation effort underestimated:** Drawing semantic boundaries for every image was time-consuming, and some images had unclear sign or symbol boundaries.
- **Heatmaps alone are insufficient:** A convincing example does not show whether a pattern holds across an entire prediction group.
- **Overinterpreting correlations:** An association between attention and logits does not establish that attention caused the prediction change. The outcome-based sampling also affects interpretation.

### Best practices I learned

- Start with a small pilot before extracting attention or annotating the full sample.
- Compare the same image before and after blur and use a common colour scale for paired heatmaps.
- Normalize attention mass by region area before comparing semantic regions.
- Keep exploration and confirmation results separate, and check individual examples that contradict the main pattern.
- Reuse saved attention arrays and masks when refining visualizations rather than repeating inference and annotation.

---

## Log of AI Interactions

### 1. Deciding the annotation sample size

- **Goal:** Determine how many images to annotate for the attention investigation.
- **Prompt (direct quote):** `WHAT TO DO HOW MANY SHOULD I DO?`
- **AI output summary:** Suggested starting with a 12-image pilot and then a target of 60 images spanning several traffic sign classes. Proposed annotating sign boundaries, symbols and backgrounds.
- **Decision:** Modified.
- **Why:** The multi-class plan was broader than necessary. I focused the final investigation on Class 26 at Gaussian blur radius 1, where Phase I had already revealed an unexpected improvement. The main sample contained 60 images across the four prediction outcome groups.
- **Problems caused:** The initial scope would have increased annotation effort without a clear benefit to the main research question.

### 2. Reviewing the manual annotation approach

- **Goal:** Decide whether manually drawing masks for each image was a practical approach.
- **Prompt (summary):** I questioned the annotation interface and whether annotating every image manually was a problem.
- **AI output summary:** Explained that manual annotation was valid but difficult to scale. Suggested limiting the initial pilot and considering semi-automatic masks or analyses that did not require semantic annotation.
- **Decision:** Partially accepted. I retained manual masks for the focused Class 26 investigation rather than adopting the broader alternative.
- **Why:** Semantic regions were necessary to test whether attention enrichment increased on the traffic light symbol. I could inspect the actual boundaries instead of assuming that automatic segmentation was reliable.
- **Problems caused:** Some images were too ambiguous to annotate reliably. The final analysis used 51 of the 60 selected images; nine were excluded.

### 3. Comparing attention across differently sized regions

- **Goal:** Make symbol, border, interior and background attention comparable.
- **Discussion summary:** How can regional attention be measured without favouring larger regions?
- **AI output summary:** The analysis developed around area-normalized enrichment: divide the fraction of total attention within a region by its fraction of image area. Compare the blurred and clean enrichment values for each image.
- **Decision:** Accepted in the final analysis.
- **Why:** A large background can receive more total attention simply because it occupies more pixels. Enrichment makes the relative concentration more interpretable. I used region comparisons and layer-wise plots rather than relying only on individual overlays.
- **Problems caused:** The measurement depends on reliable masks. It describes relative attention density, not absolute causal importance.

### 4. Investigating attention changes beyond heatmaps

- **Goal:** Check whether the apparent symbol attention increase also accompanies stronger evidence for Class 26.
- **Discussion summary:** Relate the change in symbol enrichment to the model's change in correct-class logit margin, and investigate image size as an additional possible factor.
- **AI output summary:** Supported using Spearman correlations and scatterplots with separate exploration and confirmation subsets.
- **Decision:** Accepted the margin analysis; treated the image-size analysis as secondary.
- **Why:** The symbol-enrichment and margin changes had positive associations in both exploration (rho = 0.601, n = 37) and confirmation (rho = 0.811, n = 14). The image-size association was less conclusive in confirmation, so it was not a main finding.
- **Problems caused:** The confirmation sample is small, and the pooled association may partly reflect differences between the prediction outcome groups. I did not treat the correlations as causal evidence.

### 5. Selecting examples that test the interpretation

- **Goal:** Decide which attention visualizations communicate the finding without hiding contradictory cases.
- **Prompt (summary):** Review the outputs and select the main visualizations for the final presentation.
- **AI output summary:** Recommended paired clean/blurred attention maps, layer-wise enrichment curves and the margin scatterplots, together with a persistent-error example.
- **Decision:** Accepted.
- **Why:** Image 6627 remained incorrectly classified as General Caution despite attention towards the symbol. This was useful for explaining that symbol attention does not guarantee correct recognition. The group-level plots provide evidence beyond individual examples.
- **Problems caused:** A presentation containing only corrected examples could give a misleading impression of the relationship between attention and correctness.

### 6. Refining the interactive attention explorer

- **Goal:** Explore individual images, outcome groups and transformer depths without repeating the experiments.
- **Discussion summary:** Build an interactive view using the existing saved analysis outputs.
- **AI output summary:** Proposed group, image and layer selectors, paired attention maps, regional enrichment charts and the correlation scatterplot.
- **Decision:** Accepted. The final browser dashboard reads the existing `results/main` data through `p3_dashboard.py`.
- **Why:** It makes it easier to inspect individual observations behind the aggregate plots. Paired heatmaps use the same colour scale at each depth, and the existing masks and attention arrays can be reused.
- **Problems caused:** None established in the available interaction record. The dashboard is an exploration tool, not an additional independent experiment.

---

## Limitations

- The analysis covers only Class 26 at blur radius 1.
- Semantic masks depend on manual judgement; nine selected images were excluded.
- The confirmation subset contains 14 images, including four improved images.
- Attention rollout and correlations provide descriptive evidence, not a causal explanation of the model's prediction.
