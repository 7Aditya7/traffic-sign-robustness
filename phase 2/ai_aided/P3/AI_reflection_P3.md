# AI reflection – P3, Phase II

## Research process

AI helped me plan the attention analysis, implement attention rollout and develop follow-up experiments. The first plan covered several traffic-sign classes, but I decided to focus on Class 26 because its accuracy increased under mild Gaussian blur in Phase I. This made the investigation more focused and easier to connect to the earlier results.

## Visualization and findings

AI helped with the implementation and interpretation of the visualizations. Attention heatmaps were useful for individual examples, while regional enrichment plots allowed comparisons between prediction groups. Layer-wise plots showed how cumulative attention changed with depth. The follow-up scatterplots helped investigate the relationship between symbol enrichment and classification evidence.

One important limitation was that attention around the symbol did not always lead to a correct prediction. Therefore, I could not treat attention as a direct explanation of the classification decision.

## Human intervention and difficulties

I ran the experiments locally, inspected the outputs and manually annotated 51 images. Nine images were excluded because their semantic boundaries were difficult to identify reliably. Human judgment was important for these decisions. The initial broad AI-assisted plan also needed refinement, and some of the code was difficult for me to understand, so I requested simpler formatting and explanations. The experimental logic was retained.

## Lessons learned

AI was useful for exploring methods, coding and explaining concepts. However, its suggestions needed to be checked against actual results. I learned to provide specific experimental evidence, ask focused questions and avoid accepting conclusions without verification. In particular, correlation and attention maps do not establish causation. Understanding the generated code is also important before presenting the research.

AI assisted with the initial implementation, subsequent code refinement, interpretation and drafting this documentation.
