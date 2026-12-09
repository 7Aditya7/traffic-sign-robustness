# P4 AI Interaction Log – Contrastive Attribution and Sink-Class Misclassification

**Who:** Aaditya Jha (K12542754)  
**Phase:** II – AI-assisted  
**Notebook:** ` ["P4_sink_investigation.ipynb") `  
**Model / data:** `kelvinandreas/vit-traffic-sign-GTSRB` on `tanganke/gtsrb`

## Summary: Failure Patterns & Best Practices

### Failure patterns

- **Research scope initially too broad:** The initial investigation included blank-input tests, colour similarity, texture correlation and attribution analysis. These investigations did not all contribute equally to the main research question.
- **Heatmaps alone are insufficient:** Visualizing Integrated Gradients does not establish that the highlighted regions actually influence the model's incorrect prediction.
- **Signed attribution initially overlooked:** Using absolute attribution values removes the distinction between features supporting and opposing the sink-class preference. This can lead to incorrect patch rankings.
- **Biased sample selection:** The initial pilot selected the first 12 images after sorting by ground-truth class. This produced an unrepresentative sample and meant that the preliminary deletion results could not support general conclusions.
- **Baseline sensitivity:** The spatial rankings produced by Integrated Gradients changed considerably depending on the selected reference baseline. This highlighted the importance of evaluating explanation stability.
- **Replacement artifacts:** Black patch replacement can introduce artificial visual patterns. Consequently, deletion results cannot automatically be interpreted as evidence of genuine feature importance.
- **Reproducibility problems:** Different notebook executions produced inconsistent numerical results because random-state handling and execution state were not sufficiently controlled.
- **Overinterpreting deletion results:** A reduction in the sink-versus-true-class margin does not necessarily mean that the correct prediction has been recovered. Another incorrect class may become the prediction.

### Best practices I learned

- Begin with an observed model failure and formulate a specific research question around it.
- Use contrastive Integrated Gradients when the objective is to understand why the model prefers one class over another.
- Preserve signed attribution values when identifying features that support or oppose a prediction.
- Validate attribution methods quantitatively instead of relying exclusively on visual heatmaps.
- Compare attribution-guided deletion against both random and low-ranked patch deletion.
- Keep the original target classes fixed throughout the deletion experiment.
- Use representative, stratified sampling rather than selecting images based on their sorted position.
- Evaluate Integrated Gradients completeness and sensitivity to the reference baseline.
- Compare different patch-replacement strategies because deletion results can depend on how removed regions are modified.
- Use deterministic sampling, fixed random seeds and saved experiment configurations.
- Treat preliminary results as exploratory until sampling and experimental controls have been validated.
- Distinguish between evidence that an explanation identifies influential regions and evidence that it provides a complete causal explanation.

---

## Log of AI Interactions

### 1. Identifying a research direction from sink-class misclassification

- **Goal:** Find a meaningful Phase II research direction based on the systematic classification failures observed in Phase I.
- **Discussion summary:** I explained that Gaussian noise frequently redirected predictions towards class 3, while spatter frequently redirected predictions towards class 40. I wanted to investigate why these incorrect predictions occurred rather than simply report the confusion statistics again.
- **AI output summary:** Suggested investigating the internal visual evidence contributing to sink-class predictions using attribution methods and image-region interventions.
- **Decision:** Accepted. I decided to investigate the visual information contributing to the model's preference for the incorrect sink class.
- **Why:** This connected Phase I's observed prediction failures with Phase II's objective of understanding the model's internal decision-making.
- **Problems caused:** The initial direction was still broad and needed to be converted into a specific, measurable research question.

### 2. Selecting contrastive Integrated Gradients

- **Goal:** Choose an attribution method that explains why the model prefers the incorrect sink class over the actual class.
- **Discussion summary:** I discussed possible explainability approaches, including Integrated Gradients, attention visualization and feature attribution.
- **AI output summary:** Recommended comparing the sink-class logit against the ground-truth-class logit instead of explaining a single class independently. The proposed target was:

  \[
  F(x)=z_{\text{sink}}(x)-z_{\text{true}}(x)
  \]

  AI also helped develop the PyTorch implementation using Captum.
- **Decision:** Accepted.
- **Why:** The contrastive objective directly represents the incorrect class preference being investigated. Positive attribution supports the sink-class preference, whereas negative attribution opposes it.
- **Problems caused:** The initial implementation used absolute attribution values in the patch-ranking process, which removed the distinction between positive and negative contributions. This was subsequently corrected.

### 3. Moving from attribution heatmaps to quantitative evaluation

- **Goal:** Determine whether image regions identified by Integrated Gradients actually influence the sink-class prediction.
- **Discussion summary:** I questioned whether visually convincing attribution maps were sufficient evidence for the research question.
- **AI output summary:** Suggested an attribution-guided patch-deletion experiment. The image would be divided into patches, ranked according to their attribution values and progressively modified. The resulting change in the sink-versus-true-class logit margin would be compared with random patch deletion.
- **Decision:** Accepted.
- **Why:** This provided a quantitative way to evaluate whether highly attributed regions influenced the model's preference more strongly than randomly selected regions.
- **Problems caused:** The initial design did not sufficiently distinguish between reducing the sink-class preference and actually recovering the correct prediction. Additional prediction-outcome measurements were therefore introduced.

### 4. Investigating alternative explanations for sink-class behaviour

- **Goal:** Explore whether simple image characteristics or corruption-related visual patterns could be associated with sink-class misclassification.
- **Discussion summary:** I asked AI for additional experiments that could help investigate why the model redirected predictions towards particular classes.
- **AI output summary:** Suggested three supplementary investigations:
  - Testing blank, constant-colour and random-noise images.
  - Comparing average RGB colour distances between corrupted images and clean sink-class examples.
  - Investigating correlations between Integrated Gradients attribution and local image texture.
- **Decision:** Partially accepted. I implemented these investigations as exploratory analyses but retained contrastive attribution and patch deletion as the primary research direction.
- **Why:** They provided additional ways to investigate possible model biases and corruption-related patterns without assuming that any particular visual feature caused the incorrect predictions.
- **Problems caused:** The colour and texture analyses provided descriptive associations rather than evidence of causal feature reliance. They were therefore not considered sufficient as primary findings.

### 5. Correcting the Integrated Gradients implementation

- **Goal:** Ensure that patch ranking correctly represented features supporting the incorrect sink-class preference.
- **Discussion summary:** I provided AI with the existing Integrated Gradients implementation for review.
- **AI output summary:** Identified that applying the absolute value to attribution before aggregation removed its sign. Recommended preserving signed contributions and ranking patches according to their summed positive or negative attribution.
- **Decision:** Accepted.
- **Why:** A patch with a large negative attribution opposes the sink-class preference. Ranking it as highly important for supporting the incorrect prediction would be misleading.
- **Problems caused:** The initial attribution-guided deletion results could not be interpreted reliably until the signed ranking was corrected.

### 6. Debugging the patch-deletion implementation

- **Goal:** Resolve implementation errors and ensure that the patch-deletion experiment could execute correctly.
- **Discussion summary:** During execution, the notebook produced a `NameError` because `make_replacement_baseline()` had not been defined.
- **AI output summary:** Identified the missing helper function and helped implement the replacement-baseline, patch-modification, fixed-margin evaluation and deterministic-seed functions.
- **Decision:** Accepted the corrections and reran the notebook from a clean kernel.
- **Why:** The deletion experiment required consistent image replacement, model evaluation and random-mask generation.
- **Problems caused:** The initial notebook was incomplete and could not execute all experimental stages sequentially. This demonstrated the need to test the complete notebook rather than individual code cells alone.

### 7. Reviewing the first experimental outputs

- **Goal:** Understand the generated attribution maps, deletion curves and numerical results.
- **Discussion summary:** I provided AI with the executed notebook and asked it to review the figures and determine whether the experiment was scientifically sound.
- **AI output summary:** The initial pilot showed that top-positive IG deletion produced larger reductions in the sink-versus-true-class margin than random deletion at 25% patch removal.

  Preliminary results included:

  | Corruption | Preliminary IG-minus-random difference |
  |---|---:|
  | Gaussian noise | +4.00 |
  | Spatter | +9.72 |

  AI also identified concerns with sample selection, completeness diagnostics and baseline sensitivity.
- **Decision:** Modified. I decided not to use these preliminary values as final findings.
- **Why:** The initial sampling procedure sorted images by ground-truth class and selected the first 12 samples. This introduced selection bias and made the pilot insufficiently representative.
- **Problems caused:** The initially promising deletion results could not support general conclusions about the two sink-class conditions. The experiment needed to be repeated using a more appropriate sampling procedure.

### 8. Investigating baseline sensitivity and experimental reliability

- **Goal:** Determine whether Integrated Gradients consistently identifies similar regions under different reference baselines.
- **Discussion summary:** I discussed the previously generated baseline-sensitivity results with AI.
- **AI output summary:** Highlighted that the relatively low agreement between attribution rankings suggested considerable sensitivity to baseline selection. Recommended investigating alternative replacement strategies and reporting attribution stability rather than treating one heatmap as definitive.
- **Decision:** Accepted. Baseline sensitivity was retained as an important supporting investigation.
- **Why:** An attribution method that produces substantially different spatial rankings under different baselines requires careful interpretation.
- **Problems caused:** The original sensitivity experiment also used a biased sample, so its numerical results needed to be recalculated after correcting the sampling procedure.

### 9. Developing the revised experimental notebook

- **Goal:** Consolidate the investigation into a reproducible and scientifically stronger final notebook.
- **Discussion summary:** I asked AI to review the previous notebook, correct methodological weaknesses and produce a complete implementation rather than isolated code fixes.
- **AI output summary:** The revised experimental design included:
  - Class-stratified sampling.
  - Model and class-mapping verification.
  - Signed contrastive Integrated Gradients.
  - Integration completeness diagnostics.
  - Top-positive, random and bottom-ranked patch deletion.
  - Black and blurred patch replacement.
  - Multiple deletion percentages.
  - Fixed target-class evaluation.
  - Bootstrap confidence intervals.
  - Baseline sensitivity analysis.
  - Separate Gaussian-noise and spatter investigations.
  - Improved visualizations and exported experimental results.
- **Decision:** Accepted as the revised experimental direction.
- **Why:** The revised approach addressed several weaknesses in the original implementation while retaining the central sink-class research question.
- **Problems caused:** The revised notebook still required a complete execution and validation against the actual model and dataset before its results could be considered final.

### 10. Final experimental validation and interpretation

- **Goal:** Establish which findings are sufficiently supported to include in the final submission and presentation.
- **Discussion summary:** I asked AI to review the complete experimental outputs, identify remaining problems and distinguish meaningful findings from exploratory observations.
- **AI output summary:** Recommended prioritizing the contrastive attribution and controlled deletion experiments, while retaining blank-input, colour and texture investigations as supplementary analyses. It also emphasized reporting unsuccessful explanations and counterexamples.
- **Decision:** Accepted. The final presentation will prioritize the strongest findings supported by the corrected experimental results rather than displaying every generated visualization.
- **Why:** The main research contribution is the quantitative investigation of explanation reliability, not the number of methods or heatmaps produced.
- **Problems caused:** Final conclusions remain dependent on successful execution, appropriate statistical evaluation and validation of the revised experimental sample.

---

## Limitations

- The investigation focuses on two observed sink-class conditions: Gaussian noise with sink class 3 and spatter with sink class 40. These should not be assumed to represent every corruption condition.
- Integrated Gradients depends on the selected reference baseline and integration approximation.
- Patch deletion introduces artificial image modifications and can affect model predictions independently of the information originally contained in the deleted regions.
- A reduction in the sink-versus-true-class logit margin does not necessarily mean that the model recovers the correct prediction.
- Attention and attribution methods provide different forms of evidence and should not be interpreted as direct measurements of causal feature importance.
- The initial deletion and baseline-sensitivity results were affected by biased sample selection and must not be presented as final findings.
- Statistical conclusions depend on the final sample size, image-level variability and appropriate treatment of repeated interventions.
- The final findings must be based on the successfully executed and validated revised notebook.

The investigation therefore aims to evaluate whether contrastive Integrated Gradients identifies influential image regions under controlled deletion experiments, rather than claiming that attribution maps provide a complete explanation of the model's internal decision-making.