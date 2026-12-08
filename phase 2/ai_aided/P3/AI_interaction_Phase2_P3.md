# Phase II – AI interaction record (P3)

I used ChatGPT during the AI-assisted phase. The following entries summarize the main interactions. Earlier requests are paraphrased from my project handover; they are not verbatim chat transcripts.

| Request / topic | AI suggestion or contribution | Decision and outcome |
|---|---|---|
| Plan a white-box investigation of the ViT | Suggested attention analysis across several classes. | Modified the plan to focus on Class 26 because of the unexpected Phase I result. |
| Implement attention rollout | Helped with the initial Python implementation and explained head averaging, residual connections and cumulative attention. | Used rollout to compare clean and blurred inputs at different depths. |
| Review semantic annotations | Advised against forcing annotations where boundaries were unclear. | I manually annotated 51 images and excluded nine difficult cases. |
| Investigate the observed attention changes further | Suggested comparing symbol enrichment changes with logit-margin changes and original image size; helped implement correlation analysis. | Used both follow-up analyses. The margin association was positive in both subsets, while the size result remained uncertain. |
| Interpret the plots and statistical results | Helped explain enrichment, bootstrap intervals and Spearman correlation, and warned against causal claims. | Reported associations rather than claiming that attention caused improved predictions. |
| Simplify the final code | Reformatted the script and notebook while preserving the annotation logic, output paths and calculations. | Kept existing masks and experimental outputs. AI assistance with the code is acknowledged. |

## Examples of actual prompts from the final preparation

- “so i tested only class 26 right not other. and i did not investigate why overal model accuracy descrease.” — clarified the scope of the conclusions.
- “personal understanding is missing from my part.” — requested explanations of the theory and implementation to prepare for the presentation.
- “make full simple student written no extra comment, explanaiton or unnessary descirption” — requested code cleanup, with explicit instructions not to change annotations, paths or filenames.
- “is the result same as before?” — requested a check that saved results were preserved.

AI also helped draft this record and the reflection. The earlier paraphrased interactions should be checked against the original chats if exact prompts are needed.
