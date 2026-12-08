# P3 — Browser dashboard (Phase II, AI-assisted)

Copy `p3_dashboard.py`, `p3_dashboard.html` and the `p3_dashboard_data` folder beside your existing `p3.py`. Keep `results/` unchanged.

From that directory in your existing Python environment:

```powershell
python -m pip install plotly
python p3_dashboard.py
```

Open http://127.0.0.1:8050 in Chrome. Press Ctrl+C in the terminal to stop it. If port 8050 is busy, use `python p3_dashboard.py --port 8051`.

The app reads the existing `results/main/analysis/tables/*.csv`, `results/main/manifest.csv` and `results/main/<image_id>.npz` files. It never writes to those files, runs model inference or opens the annotation tool. If the results tables are missing it uses the included snapshots of the uploaded CSVs. The snapshot does not contain attention arrays, so the heatmap viewer requires your original local results. All charts use real data. The dashboard is local only and works without internet after dependencies are installed.

Controls: subset, rollout depth, region, prediction group, image ID, clean/blur view and overlay opacity. Click an individual point in the region charts or correlation scatterplot to inspect that image. Correlation always uses final-layer symbol enrichment, regardless of the depth slider.

## Statistical refinement

`refined_figures/` contains the four new figures and a copy of the corrected summary. `P3_visualization_refinements.ipynb` generates the same figures from the original CSVs when placed beside `p3.py`. It writes new filenames only. Its last two code cells provide an optional notebook viewer; they require existing `.npz` arrays and `ipywidgets`.

The original means and bootstrap results for groups with more than one image are unchanged. For the one-image degraded confirmation group, interval bounds are blank and no uncertainty interval is drawn. Small groups still have uncertain estimates. The figures use separate region-specific vertical scales. Individual points are jittered horizontally only for visibility. No new scientific conclusions or P4 results are claimed.
