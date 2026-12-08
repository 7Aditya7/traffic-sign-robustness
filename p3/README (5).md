# P3 Phase II — attention localization

## Run on your machine
Extract ZIP, open terminal in this folder. Use Python 3.11 or 3.12. Install a PyTorch build suitable for your GPU from https://pytorch.org/get-started/locally/ if desired. Then:

```bash
python -m pip install -r requirements.txt
python test_p3_utils.py
python -m jupyter lab
```
Open `P3_attention_analysis.ipynb`, choose the installed Python kernel, run cells in order. First model/data download requires internet. Check model and dataset class mappings in section 1. CPU supported but slower. Use a fresh directory or remove stale results only after checking revisions/config changes.

## Annotation
After exporting PNGs in section 5, run `python annotate.py` in a separate desktop terminal (interactive matplotlib GUI required). Click polygon vertices, press Enter to finish. Draw outer sign, inner border edge, and symbol region(s). Review preview; accept to save. On headless systems, create `annotations/<image_id>.json` manually in exact exported image pixel coordinates: `{"outer":[[x,y],...],"inner":[[x,y],...],"symbol":[[[x,y],...]]}`. Replace placeholders with real coordinates. For ambiguous images save `{"skip":"actual reason"}`. Rerun metrics cells after annotation. Never derive masks from attention. Full masks and sample coverage are necessary for regional claims.

## P4 handoff
Share `results/revisions.json`, `experiment_manifest.json`, `sample_manifest.csv`, `predictions.csv`, `patch_rankings.csv` and annotations. P4 exports `results/ig_patch_rankings.csv` with columns `image_id,target,rank,patch_id`, one row per patch, rank zero highest positive signed ordinary IG, row-major patch indices. Use same original predicted target and exact preprocessing. Run deletion pilot first; toggle RUN_MAIN=True only after validation. The 63-image joint subset consists of 12 pilot and 51 main images (a deliberate smaller scope than the nominal 60 main target). Pilot excludes IG until P4 provides it; do not describe attention-vs-random as a completed two-technique comparison. Main comparison requires complete IG rows for main images. Gray baseline only in core; second replacement optional. Random seeds 3, patch fractions 0/10/25/50%. 

## Validation and limitations
Helper tests run on synthetic tensors; notebook code compiled and schema validated. Real Hugging Face inference not run in authoring environment (dependencies/model weights unavailable). No experimental outputs or conclusions are fabricated. Complete actual annotations, review outputs, confirm findings and complete AI log. No Phase I modifications included. Keep this AI-assisted code separate from human-only work.
