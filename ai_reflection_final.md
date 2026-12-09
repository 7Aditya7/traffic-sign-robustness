# Final Reflection on Generative AI Usage

**Team:** Everest Intelligence  
**Course:** AI & Visualization — JKU Linz  
**Project:** Beyond Accuracy: Understanding Vision Transformer Behaviour in Traffic Sign Recognition

## AI-assisted pair members

| Phase | AI-assisted pair | Members and student IDs | Designated human-only pair |
|---|---|---|---|
| Phase I | Pair A (P1 and P2) | Rudra Prasad Dhungana — K12534884; Sandesh Ghimire — K12452503 | Pair B (P3 and P4) |
| Phase II | Pair B (P3 and P4) | P3: [Aditya Khadka — K12542755]; P4: [Aaditya Jha — K12542756] | Pair A (P1 and P2) |

**Disclosure:** P2's Phase II presentation acknowledges AI support for research design, implementation and visualization. Although Pair A was designated human-only for this phase, we cannot describe its work as strictly AI-free. The exact extent of assistance and any lecturer-approved exceptions should be confirmed by P2 before submission. The comparison below refers to the designated roles and documented activities, not a controlled comparison of completely isolated AI and non-AI workflows.

## 1. Context and objectives

Our project investigates a pretrained Vision Transformer (`kelvinandreas/vit-traffic-sign-GTSRB`) on the German Traffic Sign Recognition Benchmark (`tanganke/gtsrb`). We wanted to understand the model beyond overall accuracy, especially its systematic errors under image corruption.

In Phase I, we treated the model as a black box and investigated predictions, confidence and corruption-related failure patterns. In Phase II, we examined internal representations, attention and feature attribution to understand some of the behaviours identified earlier. Both pairs worked on the same model, but pursued complementary directions. We switched the designated AI-assisted roles between phases to experience different ways of conducting visual investigations.

Our objective in AI4Vis was not to determine which pair performed better, but to understand when generative AI was useful, where it introduced additional work, and how human judgment affected the reliability of our results.

## 2. Phase I: AI-assisted and human-only investigation

### Pair A — AI-assisted (P1 and P2)

We used generative AI, particularly Claude as documented in the midpoint reflection, to help plan the inference pipeline, debug code, suggest analytical directions and develop visualizations. We asked focused questions about model preprocessing, label alignment, batching, confusion patterns and confidence. AI suggested comparing the same image across clean and corrupted conditions, which helped us move beyond aggregate accuracy.

P1 used confusion slope charts, ranked confusion pairs, change bars and image-property comparisons. P2 examined confidence distributions, high-confidence errors and individual predictions using an interactive image explorer. The slope chart was particularly useful because it showed how individual confusion pairs changed across conditions, rather than hiding these patterns inside a large confusion matrix.

The analysis showed that accuracy fell from approximately 95.4% on clean images to 85.0% under Gaussian noise, while mean confidence remained approximately 94.3%. We also found that Ahead only was misclassified as Speed Limit 60 in 29 clean images, 72 motion-blurred images and 138 Gaussian-noise images, out of 390 examples. These observations motivated further investigation of internal representations in Phase II.

### Pair B — Human-only (P3 and P4)

The second pair independently explored corruption robustness. P3 varied Gaussian blur strength on the same test images and used accuracy curves, class-level heatmaps and prediction transitions. An unexpected finding was that Traffic Signals recognition improved from 62.78% to 77.22% at blur radius 1, despite overall accuracy falling from 95.38% to 88.67%. Of 180 Traffic Signals images, 35 incorrect predictions became correct and nine correct predictions became incorrect.

P4 explored a wider range of corruptions through an interactive dashboard, including confusion networks. These networks made it possible to see when errors from several true classes converged on one predicted class. This motivated the sink-class investigation in Phase II.

### Comparison of the two pairs

Both pairs discovered that corruption changes error patterns rather than simply reducing accuracy uniformly. Pair A found that motion blur reduced Traffic Signals confusion with General Caution, while Pair B independently found an improvement under controlled Gaussian blur. These are different perturbations, so the results should not be treated as identical experiments. Nevertheless, they point to the same interesting class-specific behaviour.

AI helped Pair A explore multiple views and generate implementation alternatives. However, the human-only pair also developed useful interactive visualizations and discovered an unexpected result through systematic experimentation. This showed us that AI assistance is not a prerequisite for either creativity or meaningful research findings.

## 3. Phase II: Investigating the internal model

### Pair A — designated human-only (P1 and P2)

P1 investigated how representations develop across transformer layers, using nearest-neighbour analysis, class-centre similarity, silhouette scores and projections. A local investigation followed the Ahead only to Speed Limit 60 confusion. Instead of simply observing the final prediction, the layer-wise analysis examined when incorrectly classified examples became more similar to the competing class.

P2 investigated semantic relationships using final CLS representations, cosine similarity heatmaps and class-centroid comparisons. The results showed that visually related classes were more similar on average, although there were exceptions. In the confirmation subset, all nine high-confidence errors were closer to their predicted class centroid than their true class centroid. This is a useful association, but nine errors are not enough to establish a universal rule.

These approaches complemented one another: P1 investigated how class representations evolve, whereas P2 examined final representation relationships and their connection to confident mistakes. As disclosed above, P2 reported AI assistance, so we qualify the human-only designation rather than attributing every difference between pairs to AI use.

### Pair B — AI-assisted (P3 and P4)

#### P3: Attention localization

P3 followed up the unexpected Gaussian blur improvement for Traffic Signals. AI supported the implementation of attention rollout and the follow-up correlation analysis. Attention matrices were extracted from all 12 transformer blocks, averaged across heads and combined across layers with residual connections. The investigation moved from qualitative attention maps to quantitative comparisons of semantic regions: symbol, border, interior and background.

The heatmaps helped inspect individual examples, but visual inspection alone could not establish whether the same pattern occurred across a group. We therefore compared attention enrichment relative to region area and plotted changes across rollout depths. A follow-up scatterplot compared changes in symbol enrichment with changes in the correct-class logit margin.

Human judgment was important in the annotation process. Of 60 selected images, only 51 had reliable semantic masks; nine were excluded because their boundaries were ambiguous. The remaining images were divided into 37 exploration and 14 confirmation examples. Corrected predictions showed greater symbol enrichment and lower background enrichment on average. The positive Spearman associations (0.601 and 0.811) appeared in both subsets, but the small, outcome-stratified sample limits interpretation. A persistent-error example also showed that attention to the symbol does not guarantee a correct prediction.

This taught us to use AI-supported explanations as starting points for measurable questions, rather than accepting an attractive heatmap as proof of the model's reasoning.

#### P4: Contrastive Integrated Gradients

P4 investigated whether patches with high positive contrastive Integrated Gradients attribution supported incorrect sink-class preferences. The experiment compared top-ranked, bottom-ranked and random patches under matched replacement budgets, using the fixed difference between sink and true-class logits as the target.

The workflow required substantial refinement. An earlier pilot selected rows after sorting by true class, which overrepresented low-numbered classes. The corrected notebook uses class-stratified sampling. Another intermediate notebook still had pilot mode enabled, so its findings table represented a smoke test rather than the main experiment. The final implementation explicitly separates PILOT and MAIN outputs and defaults to the main experiment.

The main run uses 38 Gaussian-noise images and 48 spatter images, includes repeated random masks and compares black and blurred replacement. It also checks numerical completeness and attribution-ranking sensitivity to integration steps. The results support a larger reduction in incorrect class preference for top-positive patches than for random patches. However, reducing the sink preference does not always recover the true class, and replacement can create unnatural inputs.

The corrected notebook also explicitly narrows the scope: colour-similarity and local-texture hypotheses were not completed to the required standard and were not presented as findings. These refinements demonstrate why checking experimental configuration and controls is as important as producing attribution maps. The supplied notebook documents the corrections, but does not establish which individual mistakes originated in AI-generated code; we therefore do not attribute every implementation problem to AI.

## 4. How AI influenced visualization design

Our experience showed that AI was helpful when proposing alternatives, but the suitability of a visualization became clear only after inspecting real outputs.

| Example | Why the design was useful or needed refinement |
|---|---|
| Confusion matrix versus ranked pairs and slope charts | A full 43-class matrix is difficult to read and dominated by correct predictions. Selected slopes reveal changes in specific errors across corruptions. |
| Confidence distributions | Separating correct and incorrect predictions reveals confident mistakes that mean confidence alone hides. |
| Controlled blur curves | Comparing several blur strengths exposes the non-monotonic response of Traffic Signals. |
| Confusion networks | Incoming arrows reveal concentration of errors in sink classes. |
| Layer-wise representation plots and similarity heatmaps | These distinguish when class relationships develop from which classes are similar at the end of the network. |
| Attention maps followed by enrichment curves and scatterplots | Maps provide qualitative examples; group-level plots test whether the observed pattern is systematic. |
| Attribution maps followed by deletion curves | Controlled replacement tests whether highlighted patches are more influential than random patches under the tested intervention. |

We did not keep every visualization. For example, AI-generated charts initially contained overlapping labels, truncated legends and scales that obscured small bars. Inspecting the actual data helped us shorten class names, adjust label placement and improve readability. We also selected a smaller number of meaningful figures for the final presentation instead of showing every exploratory output.

## 5. Failure patterns and human verification

The most important lesson was that plausible AI outputs were not necessarily correct.

| Documented issue | Verification or correction | Lesson |
|---|---|---|
| AI stated that Class 26 contained 360 test images. | The notebook showed 180. Counts were checked and included alongside rates. | Verify factual claims against actual data. |
| AI described misclassified Ahead only images as dark or backlit. | Image statistics showed that incorrect images were brighter on average, with median brightness 101 versus 53, and higher contrast. These statistics include the background and do not establish causality. | Test visual interpretations quantitatively. |
| AI-generated charts worked on synthetic examples but were difficult to read on real data. | Labels, legends and axis choices were refined after rendering actual plots. | Inspect real outputs, not just successful execution. |
| Suggested loading or dependency fixes did not always work. | Full tracebacks, local dataset caches and actual software versions were used to resolve issues. | Give AI precise environmental context and test changes locally. |
| P3 semantic masks had ambiguous boundaries. | Nine masks were excluded from quantitative analysis. | Human assessment is necessary for reliable annotations. |
| P4 pilot sampling and run-mode configuration were unsuitable for final reporting. | Class-stratified sampling and separate pilot/main output folders were implemented. | Validate experiment design, configuration and denominators before interpreting results. |

During Phase I, we verified dataset and model labels, prediction row counts, probability-vector dimensions, probability sums and consistency between confidence scores and predicted classes. During Phase II, verification extended to representation comparisons, attention-mask quality, sample selection, fixed attribution targets and numerical diagnostics. These checks were necessary regardless of whether code was written with AI assistance.

## 6. Similarities and differences in the final findings

The two pairs provided different perspectives on the same model. Representation analysis showed that incorrect images can become increasingly similar to an incorrect class in later layers. Attention analysis showed that corrected Traffic Signals images tend to exhibit greater symbol enrichment after mild blur. Attribution-based patch replacement showed sensitivity to specific regions supporting selected sink-class errors.

These findings are complementary, not direct replications of the same experiment. Representation similarity and attention enrichment are descriptive associations. The patch replacement experiment adds intervention-based evidence, but does not provide a complete causal account of internal reasoning. Both pairs therefore contributed to a more complete understanding of the model than any single visualization could provide.

We cannot conclude that AI caused one pair to obtain better results. The tasks, methods, sample sizes and researchers differed, and P2's reported AI assistance further limits the comparison. What we can conclude is that AI expanded the available analytical options, while the reliability of the results depended on how carefully those options were tested.

## 7. How our collaboration with AI evolved

Early in the project, we mainly used AI for broad planning, debugging and generating visualization code. As the investigation progressed, we found that broad requests could produce too many plots, unsupported interpretations or suggestions that did not match our environment.

A more effective workflow was to provide the actual code or output, ask a focused question, run the proposed change on a small sample, inspect the result and refine it before running the full experiment. In Phase II, the emphasis shifted from generating explanations to testing them: attention maps were followed by region-based measurements, while attribution maps were followed by controlled replacement and numerical checks.

AI was most helpful in implementation, exploring alternative designs and suggesting follow-up analyses. It was less reliable when interpreting visual patterns without supporting statistics, recalling dataset-specific facts or assuming that a working script represented a valid experiment. Human intervention remained especially important when choosing the research direction, assessing annotation quality, checking configuration, selecting meaningful figures and deciding how strongly a result could be stated.

## 8. Best practices for future projects

1. Provide AI with the relevant code, actual outputs, full error tracebacks and environment details.
2. Ask one focused analytical or implementation question at a time.
3. Test generated code on a small sample before running expensive experiments.
4. Check class mappings, sample identities, counts, denominators and output consistency.
5. Inspect every visualization using real data and explain why it answers the research question.
6. Treat AI interpretations as hypotheses until supported by measurements; retain counterexamples and negative results.
7. Separate exploratory, pilot and main results, and document experimental configurations.
8. Record important prompts, accepted and rejected suggestions, corrections and actual AI usage as the work progresses.

## 9. Conclusion

Generative AI helped us explore more analytical directions, implement visualizations and investigate internal model behaviour. However, it did not remove the need for careful reasoning or validation. The human-only work also produced important discoveries, particularly the controlled blur experiment and corruption-specific error patterns.

Our main takeaway is that AI is most useful as a collaborative tool for exploration and implementation, not as an authority on scientific conclusions. The results we trust are those supported by the actual predictions, visualizations and experimental checks, regardless of how the initial idea or code was produced  
