"""
Dashboard: how does the traffic sign model fail, and how much worse does it get when the
images are corrupted (motion blur, spatter, noise ...)?

    python run_inference.py      (once, creates outputs/predictions.parquet)
    python dashboard.py          (then open http://127.0.0.1:8050)
    python dashboard.py --no-images    (don't load the sign photos)
"""
import argparse
import base64
import io
import math
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from sklearn.metrics import f1_score

CLEAN = "test"          # the uncorrupted test set
SHOW_IMAGES = True


# ---------------------------------------------------------------- data
parser = argparse.ArgumentParser()
parser.add_argument("--predictions", default="outputs/predictions.parquet")
parser.add_argument("--port", type=int, default=8050)
parser.add_argument("--no-images", action="store_true")
args = parser.parse_args()
SHOW_IMAGES = not args.no_images

df = pd.read_parquet(args.predictions)
required_columns = {"split", "idx", "label", "label_name", "prediction", "prediction_name", "confidence"}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    raise ValueError(f"Prediction file is missing required columns: {sorted(missing_columns)}")
if df.duplicated(["split", "idx"]).any():
    raise ValueError("Prediction file contains duplicate (split, idx) rows")
if not df["confidence"].between(0, 1).all():
    raise ValueError("Confidence values must be between 0 and 1")
df["correct"] = df["label"] == df["prediction"]

# clean test first, then the corruptions alphabetically, train (if present) last
others = sorted(s for s in df["split"].unique() if s not in (CLEAN, "train"))
splits = [CLEAN] + others + (["train"] if "train" in df["split"].values else [])
splits = [s for s in splits if s in df["split"].values]

names = {}
for _, r in df[["label", "label_name"]].drop_duplicates().iterrows():
    names[int(r["label"])] = r["label_name"]
for _, r in df[["prediction", "prediction_name"]].drop_duplicates().iterrows():
    names.setdefault(int(r["prediction"]), r["prediction_name"])
class_ids = sorted(names)


def short(c, n=34):
    name = names[c]
    return f"{c}: {name[:n]}" + ("…" if len(name) > n else "")


# Pairing check: same row IDs and labels are necessary for image-level comparisons,
clean = df[df["split"] == CLEAN].sort_values("idx")
paired = {}
pairing_notes = {}
for s in splits:
    d = df[df["split"] == s].sort_values("idx")
    if s in (CLEAN, "train"):
        paired[s] = False
        continue
    unique_ids = not d["idx"].duplicated().any() and not clean["idx"].duplicated().any()
    same_ids = unique_ids and clean["idx"].tolist() == d["idx"].tolist()
    same_labels = same_ids and clean["label"].tolist() == d["label"].tolist()
    paired[s] = bool(same_labels)
    pairing_notes[s] = "row indices and labels align" if same_labels else "row indices/labels do not align"

acc = df.groupby("split")["correct"].mean()
error_by_class = df.groupby(["label", "split"])["correct"].apply(lambda x: 1 - x.mean()).unstack()
support = df.groupby(["split", "label"]).size()


def calibration(d, bins=10):
    """accuracy vs confidence per confidence bin, plus the expected calibration error"""
    b = np.minimum((d["confidence"] * bins).astype(int), bins - 1)
    t = d.assign(bin=b).groupby("bin").agg(n=("correct", "size"), conf=("confidence", "mean"), acc=("correct", "mean"))
    ece = (t["n"] / t["n"].sum() * (t["acc"] - t["conf"]).abs()).sum()
    return t, ece


def paired_rows(split):
    """Return clean/corrupt rows joined by idx after validating one-to-one alignment."""
    if not paired.get(split, False):
        return pd.DataFrame()
    c = clean[["idx", "label", "correct", "prediction"]].rename(
        columns={"label": "label_clean", "correct": "correct_clean", "prediction": "pred_clean"})
    d = df[df["split"] == split].copy()
    m = d.merge(c, on="idx", how="inner", validate="one_to_one")
    if len(m) != len(d) or not (m["label"] == m["label_clean"]).all():
        return pd.DataFrame()
    return m


def transition_counts(split):
    """Counts of clean correctness -> corrupted correctness for paired images."""
    m = paired_rows(split)
    if m.empty:
        return None
    return pd.crosstab(
        pd.Categorical(m["correct_clean"].map({True: "Correct", False: "Wrong"}),
                       categories=["Correct", "Wrong"]),
        pd.Categorical(m["correct"].map({True: "Correct", False: "Wrong"}),
                       categories=["Correct", "Wrong"]),
        dropna=False,
    ).reindex(index=["Correct", "Wrong"], columns=["Correct", "Wrong"], fill_value=0)


def transition_figure(split):
    counts = transition_counts(split)
    if counts is None:
        return go.Figure().update_layout(title="Image-level transitions unavailable: pairing check failed")
    z = counts.values
    labels = [[f"{int(v):,}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Corrupted: correct", "Corrupted: wrong"],
        y=["Clean: correct", "Clean: wrong"], text=labels, texttemplate="%{text}",
        colorscale="Blues", hovertemplate="%{y} → %{x}<br>Images: %{z:,}<extra></extra>",
        colorbar={"title": "Images"}))
    fig.update_layout(title=f"Clean → {split}: prediction outcome transitions", height=330,
                      margin={"l": 130, "r": 20, "t": 55, "b": 80}, plot_bgcolor="white")
    return fig


# ---------------------------------------------------------------- images
@lru_cache(maxsize=4)
def get_dataset(split):
    from datasets import load_dataset
    return load_dataset("tanganke/gtsrb", split=split)


@lru_cache(maxsize=2000)
def image_src(split, idx):
    if not SHOW_IMAGES:
        return None
    try:
        img = get_dataset(split)[int(idx)]["image"].convert("RGB").resize((160, 160))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def tile(split, idx, caption):
    src = image_src(split, idx)
    pic = html.Img(src=src, style={"width": "160px", "height": "160px", "objectFit": "contain", "background": "#f8fafc"}) if src else \
        html.Div("no image", style={"width": "160px", "height": "160px", "background": "#eee"})
    return html.Div([pic, html.Div(caption)], style={"width": "164px", "fontSize": "12px", "textAlign": "center"})


# ---------------------------------------------------------------- figures that don't depend on the dropdown
def overview_figure():
    colors = ["#2563eb" if s == CLEAN else "#f97316" for s in splits]
    fig = go.Figure(go.Bar(x=splits, y=acc[splits] * 100, marker_color=colors,
                           text=[f"{a:.1%}" for a in acc[splits]], textposition="outside"))
    fig.update_layout(title="Accuracy per split", yaxis={"title": "Accuracy (%)", "range": [0, 108]},
                      height=380, margin={"t": 50, "b": 40}, plot_bgcolor="white")
    return fig


def overview_table():
    rows = []
    for s in splits:
        d = df[df["split"] == s]
        wrong = d[~d["correct"]]
        _, ece = calibration(d)
        rows.append({
            "Split": s,
            "Accuracy": f"{acc[s]:.2%}",
            "Change vs clean (pp)": "-" if s == CLEAN else f"{(acc[s] - acc[CLEAN]) * 100:+.2f}",
            "Errors": len(wrong),
            "Macro F1": f"{f1_score(d['label'], d['prediction'], average='macro', zero_division=0):.3f}",
            "Avg confidence when wrong": f"{wrong['confidence'].mean():.1%}" if len(wrong) else "-",
            "ECE": f"{ece:.3f}",
        })
    return pd.DataFrame(rows)


def heatmap_figure():
    cols = [s for s in splits if s != "train"]
    table = error_by_class[cols]
    # worst classes (on average over the corrupted splits) at the top
    order = table[[c for c in cols if c != CLEAN]].mean(axis=1).sort_values(ascending=False).index \
        if len(cols) > 1 else table.index
    table = table.loc[order]
    text = [[f"{short(c, 50)}<br>{s}: {table.loc[c, s]:.1%} error<br>n={int(support.get((s, c), 0))}" for s in cols] for c in table.index]
    fig = go.Figure(go.Heatmap(z=table.values * 100, x=cols, y=[short(c, 38) for c in table.index],
                               text=text, hoverinfo="text", colorscale="Reds",
                               colorbar={"title": "Error %"}))
    fig.update_layout(title="Error rate of every sign under every corruption (worst signs on top)",
                      height=1050, margin={"l": 300, "t": 60, "r": 90}, yaxis={"autorange": "reversed", "tickfont": {"size": 11}})
    return fig


def headline():
    if not others:
        return ""
    drops = {s: (acc[CLEAN] - acc[s]) * 100 for s in others}
    worst = max(drops, key=drops.get)
    best = min(drops, key=drops.get)
    return (f"On the clean test set the model reaches {acc[CLEAN]:.2%}. The most damaging corruption is "
            f"{worst} ({drops[worst]:.1f} percentage points lost), the least damaging is {best} "
            f"({drops[best]:.1f} pp lost).")


# ---------------------------------------------------------------- confusion network
def get_edges(split):
    wrong = df[(df["split"] == split) & ~df["correct"]]
    return wrong.groupby(["label", "prediction"]).size().rename("count").reset_index()


edges_by_split = {s: get_edges(s) for s in splits}
angle = {c: 2 * math.pi * i / len(class_ids) - math.pi / 2 for i, c in enumerate(class_ids)}
pos = {c: (math.cos(angle[c]), math.sin(angle[c])) for c in class_ids}


def visible_edges(split, view, min_count, top, focus):
    if view == "extra" and split != CLEAN:
        # Count newly broken images (clean-correct -> corrupted-wrong) by confusion pair.
        m = paired_rows(split)
        if m.empty:
            return pd.DataFrame(columns=["label", "prediction", "count"])
        new_errors = m[m["correct_clean"] & ~m["correct"]]
        e = new_errors.groupby(["label", "prediction"]).size().rename("count").reset_index()
    else:
        e = edges_by_split[split].copy()
    e = e[e["count"] >= min_count]
    if focus is not None:
        e = e[(e["label"] == focus) | (e["prediction"] == focus)]
    return e.sort_values("count", ascending=False).head(int(top))


def network_figure(split, view, min_count, top, focus):
    e = visible_edges(split, view, min_count, top, focus)
    fig = go.Figure()
    max_count = max(e["count"].max(), 1) if len(e) else 1

    mid_x, mid_y, mid_data, mid_text = [], [], [], []
    for r in e.itertuples():
        s, t = int(r.label), int(r.prediction)
        (x0, y0), (x1, y1) = pos[s], pos[t]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        # shift the arrow sideways a bit so A->B and B->A don't overlap
        ox, oy = -uy * 0.02, ux * 0.02
        start = (x0 + ux * 0.07 + ox, y0 + uy * 0.07 + oy)
        end = (x1 - ux * 0.07 + ox, y1 - uy * 0.07 + oy)
        if focus is None:
            color = "rgba(100,116,139,0.6)"
        else:
            color = "rgba(234,88,12,0.85)" if s == focus else "rgba(2,132,199,0.85)"
        fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowwidth=1 + 3 * r.count / max_count, arrowcolor=color)
        mid_x.append((start[0] + end[0]) / 2)
        mid_y.append((start[1] + end[1]) / 2)
        mid_data.append([s, t])
        mid_text.append(f"{names[s]}<br>mistaken for<br>{names[t]}<br><b>{int(r.count)} images</b>")
    # trace 0 = invisible markers on the arrows (so they can be hovered / clicked)
    fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers", marker={"size": 14, "opacity": 0},
                             customdata=mid_data, hovertext=mid_text, hoverinfo="text"))

    # trace 1 = the 43 sign classes
    err = [error_by_class.loc[c, split] if c in error_by_class.index else 0 for c in class_ids]
    sup = [support.get((split, c), 0) for c in class_ids]
    node_text = [f"<b>{names[c]}</b><br>{int(n)} images, error rate {er:.1%}" for c, n, er in zip(class_ids, sup, err)]
    fig.add_trace(go.Scatter(
        x=[pos[c][0] for c in class_ids], y=[pos[c][1] for c in class_ids], mode="markers+text",
        text=[str(c) for c in class_ids], textfont={"size": 10}, customdata=[[c] for c in class_ids],
        hovertext=node_text, hoverinfo="text",
        marker={"size": [16 + 14 * math.sqrt(n / max(sup)) for n in sup], "color": err, "colorscale": "Reds",
                "cmin": 0, "cmax": max(0.3, max(err)), "line": {"width": 2, "color": "#334155"},
                "colorbar": {"title": "Error rate", "tickformat": ".0%", "len": 0.6}}))
    fig.update_layout(height=850, showlegend=False, margin={"l": 5, "r": 5, "t": 5, "b": 5},
                      xaxis={"visible": False, "range": [-1.25, 1.25]},
                      yaxis={"visible": False, "range": [-1.25, 1.25], "scaleanchor": "x"},
                      plot_bgcolor="white")
    return fig


def top_confusions_table(split, view, min_count, top, focus):
    e = visible_edges(split, view, min_count, top, focus)
    rows = [{"True sign": short(int(r.label), 40), "Predicted as": short(int(r.prediction), 40),
             "Images": int(r.count)} for r in e.itertuples()]
    return dash_table.DataTable(data=rows, columns=[{"name": c, "id": c} for c in ["True sign", "Predicted as", "Images"]],
                                style_cell={"textAlign": "left", "fontSize": "12px"}, style_header={"fontWeight": "bold"})


def mistake_tiles(split, mask, n=8):
    d = df[(df["split"] == split) & mask].sort_values("confidence", ascending=False).head(n)
    return html.Div([tile(split, r.idx, f"pred {r.prediction} ({r.confidence:.0%})") for r in d.itertuples()],
                    style={"display": "flex", "flexWrap": "wrap", "gap": "8px"})


def top5_examples(split, mask, n=5):
    """Compact top-5 prediction view when the inference file contains that metadata."""
    if "top5_predictions" not in df.columns or "top5_probabilities" not in df.columns:
        return html.P("Top-5 outputs are unavailable in this prediction file. Rerun the updated run_inference.py to include them.", style=note)
    d = df[(df["split"] == split) & mask].sort_values("confidence", ascending=False).head(n)
    rows = []
    for r in d.itertuples():
        ids = list(r.top5_predictions) if r.top5_predictions is not None else []
        probs = list(r.top5_probabilities) if r.top5_probabilities is not None else []
        ranked = " | ".join(f"{names.get(int(cid), str(cid))} ({float(prob):.1%})" for cid, prob in zip(ids, probs))
        rows.append({"Image idx": int(r.idx), "True class": names.get(int(r.label), str(r.label)),
                     "Prediction": names.get(int(r.prediction), str(r.prediction)),
                     "Confidence": f"{float(r.confidence):.1%}", "Top-5 alternatives": ranked})
    return dash_table.DataTable(data=rows, columns=[{"name": c, "id": c} for c in
        ["Image idx", "True class", "Prediction", "Confidence", "Top-5 alternatives"]],
        style_cell={"textAlign": "left", "fontSize": "11px", "whiteSpace": "normal", "height": "auto", "minWidth": "90px"},
        style_data={"whiteSpace": "normal", "height": "auto"}, style_header={"fontWeight": "bold"})


# ---------------------------------------------------------------- cross-corruption confusion pairs
# These helpers summarise every (true, predicted) confusion pair over EVERY split at once, so that a
# pair which is unremarkable on clean data but spikes under one particular corruption surfaces on its
# own merit, whichever classes and whichever corruption it happens to involve.
def _pair_counts(split):
    d = df[(df["split"] == split) & (~df["correct"])]
    g = d.groupby(["label", "prediction"]).size().rename("count").reset_index()
    if g.empty:
        g["rate"] = pd.Series(dtype=float)
    else:
        g["rate"] = g.apply(lambda r: r["count"] / support.get((split, int(r["label"])), np.nan), axis=1)
    g["split"] = split
    return g


pair_counts_by_split = {s: _pair_counts(s) for s in splits if s != "train"}
pairs_long = pd.concat(pair_counts_by_split.values(), ignore_index=True) if pair_counts_by_split else \
    pd.DataFrame(columns=["label", "prediction", "count", "rate", "split"])
_clean_pair_rate = pairs_long[pairs_long["split"] == CLEAN].set_index(["label", "prediction"])["rate"] \
    if not pairs_long.empty else pd.Series(dtype=float)


def reverse_rate(label, pred, split):
    """Rate at which the *reverse* confusion (pred's true images predicted as label) occurs in `split`."""
    sup = support.get((split, pred), 0)
    if not sup:
        return 0.0
    d = df[df["split"] == split]
    cnt = int(((d["label"] == pred) & (d["prediction"] == label)).sum())
    return cnt / sup


def pair_confidence(label, pred, split):
    d = df[(df["split"] == split) & (df["label"] == label) & (df["prediction"] == pred)]
    return float(d["confidence"].median()) if len(d) else np.nan


def flip_set(label, pred, ref_split):
    """idx of images that were correct on clean (true=label) and are predicted `pred` under ref_split."""
    m = paired_rows(ref_split)
    if m.empty:
        return pd.Series([], dtype=m["idx"].dtype if "idx" in m.columns else object)
    sub = m[m["correct_clean"] & (m["label"] == label) & (m["prediction"] == pred)]
    return sub["idx"]


def newly_broken_stats(label, pred, ref_split):
    m = paired_rows(ref_split)
    if m.empty:
        return 0, 0.0
    sub = m[(m["label"] == label) & m["correct_clean"]]
    base = len(sub)
    if not base:
        return 0, 0.0
    n = int((sub["prediction"] == pred).sum())
    return n, n / base


def pair_summary_table(min_count=15, top_n=40):
    """One row per (true, predicted) pair, ranked by how much worse its rate gets under the single
    worst corruption, relative to clean. No class or corruption is named in this logic."""
    if pairs_long.empty:
        return pd.DataFrame()
    corrupted = pairs_long[(pairs_long["split"] != CLEAN)].copy()
    corrupted = corrupted[corrupted["count"] >= min_count]
    rows = []
    for (label, pred), g in corrupted.groupby(["label", "prediction"]):
        if label == pred:
            continue
        worst = g.loc[g["rate"].idxmax()]
        split, worst_rate = worst["split"], float(worst["rate"])
        clean_rate = float(_clean_pair_rate.get((label, pred), 0.0))
        n_broke, pct_broke = newly_broken_stats(int(label), int(pred), split)
        rows.append({
            "_label": int(label), "_pred": int(pred), "_split": split,
            "True sign": short(int(label), 34), "Predicted as": short(int(pred), 34),
            "Worst corruption": split,
            "Clean rate": clean_rate, "Worst rate": worst_rate,
            "Δ vs clean (pp)": (worst_rate - clean_rate) * 100,
            "Newly broken (n)": n_broke, "Newly broken (%)": pct_broke,
            "Reverse rate (asymmetry)": reverse_rate(int(label), int(pred), split),
            "Median confidence of error": pair_confidence(int(label), int(pred), split),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("Δ vs clean (pp)", ascending=False).head(int(top_n)).reset_index(drop=True)


def pair_table_display(table):
    disp = table.drop(columns=["_label", "_pred", "_split"], errors="ignore").copy()
    for c in ["Clean rate", "Worst rate", "Reverse rate (asymmetry)", "Newly broken (%)"]:
        if c in disp:
            disp[c] = disp[c].map(lambda v: f"{v:.1%}" if pd.notna(v) else "-")
    if "Δ vs clean (pp)" in disp:
        disp["Δ vs clean (pp)"] = disp["Δ vs clean (pp)"].map(lambda v: f"{v:+.1f}")
    if "Median confidence of error" in disp:
        disp["Median confidence of error"] = disp["Median confidence of error"].map(
            lambda v: f"{v:.1%}" if pd.notna(v) else "-")
    return disp


def pair_rate_figure(label, pred):
    xs, ys = [], []
    for s in splits:
        if s == "train":
            continue
        sup = support.get((s, label), 0)
        d = df[(df["split"] == s) & (df["label"] == label) & (df["prediction"] == pred)]
        xs.append(s)
        ys.append(len(d) / sup * 100 if sup else 0)
    colors = ["#2563eb" if x == CLEAN else "#f97316" for x in xs]
    fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=colors, text=[f"{y:.1f}%" for y in ys], textposition="outside"))
    fig.update_layout(title=f"Rate of {short(label,30)} → {short(pred,30)}, by split",
                      yaxis={"title": "% of true-class images"}, height=340,
                      margin={"t": 50, "b": 40}, plot_bgcolor="white")
    return fig


def persistence_table(label, pred, ref_split):
    idx = flip_set(label, pred, ref_split)
    if not len(idx):
        return pd.DataFrame()
    rows = []
    for s in splits:
        if s == "train":
            continue
        d = df[(df["split"] == s) & (df["idx"].isin(idx))]
        if d.empty:
            continue
        still = int((d["prediction"] == pred).sum())
        back = int((d["prediction"] == label).sum())
        rows.append({
            "Split": s, "n": len(d),
            f"Still predicted {short(pred,24)}": still,
            "% still flipped": still / len(d),
            f"Back to correct ({short(label,24)})": back,
            "Other wrong class": len(d) - still - back,
        })
    return pd.DataFrame(rows)


def top5_rank_figure(label, pred, ref_split):
    if "top5_predictions" not in df.columns:
        return None
    idx = flip_set(label, pred, ref_split)
    if not len(idx):
        return None
    clean_rows = clean[clean["idx"].isin(idx)]
    labels = []
    for r in clean_rows.itertuples():
        ids = [int(x) for x in (r.top5_predictions if r.top5_predictions is not None else [])]
        labels.append(f"rank {ids.index(pred) + 1}" if pred in ids else "not in top-5")
    if not labels:
        return None
    counts = pd.Series(labels).value_counts()
    order = [f"rank {i}" for i in range(1, 6)] + ["not in top-5"]
    counts = counts.reindex([o for o in order if o in counts.index])
    fig = go.Figure(go.Bar(x=counts.index.tolist(), y=counts.values, marker_color="#0ea5e9",
                           text=counts.values, textposition="outside"))
    fig.update_layout(title=f"On the CLEAN image, before corruption: where did '{short(pred,26)}' "
                            f"already rank among the top-5 guesses?",
                      yaxis={"title": "Images"}, height=320, margin={"t": 60, "b": 40}, plot_bgcolor="white")
    return fig


def pair_example_tiles(label, pred, ref_split, n=6):
    idx = flip_set(label, pred, ref_split)
    if not len(idx):
        return html.P("No matched flipped images found for this pair/split.", style=note)
    d = df[(df["split"] == ref_split) & (df["idx"].isin(idx))].sort_values("confidence", ascending=False).head(n)
    tiles = []
    for r in d.itertuples():
        tiles.append(html.Div([tile(CLEAN, r.idx, "clean (correct)"),
                               html.Div("→", style={"fontSize": "20px", "alignSelf": "center"}),
                               tile(ref_split, r.idx, f"{ref_split}: {r.confidence:.0%} conf.")],
                              style={"display": "flex", "gap": "4px", "padding": "6px", "border": "1px solid #eee"}))
    return html.Div(tiles, style={"display": "flex", "flexWrap": "wrap", "gap": "10px"})


# ---------------------------------------------------------------- layout
card = {"background": "white", "border": "1px solid #ddd", "borderRadius": "10px", "padding": "14px", "marginBottom": "16px"}
note = {"color": "#444", "fontSize": "14px"}

app = Dash(__name__)
app.title = "GTSRB robustness dashboard"
app.layout = html.Div(style={"maxWidth": "1250px", "margin": "auto", "padding": "16px",
                             "fontFamily": "Arial, sans-serif", "background": "#f6f7f9"}, children=[
    html.H2("Traffic sign model: confusions and robustness to image corruptions"),
    html.Div("Model: kelvinandreas/vit-traffic-sign-GTSRB    Data: tanganke/gtsrb", style=note),

    # 1 ------------------------------------------------------------
    html.H3("1. Overview: how much do the corruptions hurt?"),
    html.Div([
        # html.P("Corrupted splits are compared with the clean test split. Image-level transitions are shown only when row indices and labels align; this alignment should be checked against the dataset's source-image construction before interpreting it as proof of identical source images.", style=note),
        html.P(headline(), style={"fontWeight": "bold"}),
        dcc.Graph(figure=overview_figure()),
        dash_table.DataTable(data=overview_table().to_dict("records"),
                             columns=[{"name": c, "id": c} for c in overview_table().columns],
                             style_cell={"textAlign": "left", "fontSize": "13px"}, style_header={"fontWeight": "bold"}),
        html.P("ECE (expected calibration error) = how far the model's confidence is from its real accuracy; lower is better.",
               style={**note, "marginTop": "8px"}),
    ], style=card),

    # 2 ------------------------------------------------------------
    html.H3("2. Which signs break?"),
    html.Div([
        html.P("Each row is one sign, each column one split. Dark red = the model often gets that sign wrong. "
               "Look for rows that are light in the clean column but dark under a corruption: those signs are fragile.", style=note),
        dcc.Graph(figure=heatmap_figure()),
    ], style=card),

    # split picker for the rest of the page
    html.Div([html.B("Split to inspect (sections 3, 4 and 5):  "),
              dcc.Dropdown(splits, "motion_blur" if "motion_blur" in splits else (others[0] if others else CLEAN), id="split", clearable=False,
                           style={"width": "260px", "display": "inline-block", "verticalAlign": "middle"})],
             style={**card, "position": "sticky", "top": "0", "zIndex": 5}),
    html.Div(id="kpis", style={"display": "flex", "gap": "10px", "marginBottom": "16px", "flexWrap": "wrap"}),

    # 3 ------------------------------------------------------------
    html.H3("3. What does the corruption change for individual images?"),
    html.Div([html.Div(id="flipped"), dcc.Graph(id="transitions")], style=card),

    # 4 ------------------------------------------------------------
    html.H3("4. Confusion network: which signs get mixed up?"),
    html.Div([
        html.P("Each circle is a sign class (the number is the class id, bigger = more images, redder = more errors). "
               "An arrow A to B means: images of sign A were predicted as sign B. Thicker arrow = more images. "
               "Hover for names, click a circle or an arrow to see example photos. "
               "Pick a focus sign to see only its mistakes (orange = it is mistaken for others, blue = others are mistaken for it).",
               style=note),
        html.Div([
            html.Div([html.Label("Arrows to show"),
                      dcc.RadioItems([{"label": " all errors", "value": "all"},
                                      {"label": " only errors added by the corruption (vs clean)", "value": "extra"}],
                                     "all", id="view")], style={"flex": 2}),
            html.Div([html.Label("Min. images per arrow"), dcc.Slider(1, 40, 1, value=4, id="min-count", marks=None,
                                                                      tooltip={"always_visible": True})], style={"flex": 2}),
            html.Div([html.Label("Max. arrows"), dcc.Slider(10, 80, 10, value=20, id="top", marks=None,
                                                            tooltip={"always_visible": True})], style={"flex": 2}),
            html.Div([html.Label("Focus sign"), dcc.Dropdown([{"label": short(c), "value": c} for c in class_ids], None,
                                                              id="focus", placeholder="all signs")], style={"flex": 2}),
        ], style={"display": "flex", "gap": "16px", "marginBottom": "10px"}),
        html.Div([
            html.Div(dcc.Graph(id="network", config={"displayModeBar": False}), style={"flex": 3}),
            html.Div(id="details", style={"flex": 1.3, "minWidth": "300px", "maxHeight": "700px", "overflowY": "auto"}),
        ], style={"display": "flex", "gap": "12px"}),
        html.H4("Most frequent confusions with the current settings"),
        html.Div(id="pairs"),
    ], style=card),

    # 5 ------------------------------------------------------------
    html.H3("5. Can the model's confidence be trusted?"),
    html.Div([
        html.P("Left: if the model says 90% it should be right 90% of the time (points on the dashed line). "
               "Points under the line mean over-confidence. Right: how confident the model is when it is right vs when it is wrong.",
               style=note),
        html.Div([dcc.Graph(id="reliability", style={"flex": 1}), dcc.Graph(id="conf-hist", style={"flex": 1})],
                 style={"display": "flex"}),
    ], style=card),

    # 6 ------------------------------------------------------------
    html.H3("6. Cross-corruption confusion pairs: what gets worse, and under which corruption?"),
    html.Div([
        html.P("Every true→predicted pair, checked across ALL splits at once, ranked by how much its rate "
               "jumps under its single worst corruption versus clean. A pair sitting near the top with a small "
               "clean rate and a large jump under one specific corruption is a corruption-specific failure, not "
               "just an inherently hard pair of signs. 'Reverse rate' is the same corruption's rate for the "
               "opposite direction (predicted↔true swapped) — a big gap between a pair and its reverse means "
               "the confusion is asymmetric. Click a row to load it into section 7 below. Sort any column by clicking its header.",
               style=note),
        html.Div([html.Label("Min. images for a pair to be considered (in its worst split)"),
                  dcc.Slider(5, 60, 5, value=15, id="pair-min-count", marks=None,
                             tooltip={"always_visible": True})], style={"maxWidth": "480px", "marginBottom": "10px"}),
        html.Div(id="pair-table"),
    ], style=card),

    # 7 ------------------------------------------------------------
    html.H3("7. Pair explorer: follow one true→predicted pair across every corruption"),
    html.Div([
        html.P("Pick a true sign and a predicted (wrong) sign — or click a row above. The bar chart shows this "
               "pair's rate under every split, so a corruption-specific spike is visible at a glance. The "
               "persistence table follows the exact images that flip under the worst corruption through every "
               "other corruption, to show whether they are failures of those images in general or specific to "
               "one corruption. The rank chart (when top-5 data is available) shows whether the wrong class was "
               "already competitive on the clean image before corruption pushed it to the top.", style=note),
        html.Div([
            html.Div([html.Label("True sign"), dcc.Dropdown([{"label": short(c), "value": c} for c in class_ids],
                                                             None, id="pe-label", placeholder="choose a sign")],
                     style={"flex": 1}),
            html.Div([html.Label("Predicted as"), dcc.Dropdown([{"label": short(c), "value": c} for c in class_ids],
                                                                None, id="pe-pred", placeholder="choose a sign")],
                     style={"flex": 1}),
        ], style={"display": "flex", "gap": "16px", "marginBottom": "12px"}),
        html.Div(id="pe-body"),
    ], style=card),
])


# ---------------------------------------------------------------- callbacks
def kpi(title, value, sub=""):
    return html.Div([html.Div(title, style={"fontSize": "12px", "color": "#666"}),
                     html.Div(value, style={"fontSize": "22px", "fontWeight": "bold"}),
                     html.Div(sub, style={"fontSize": "12px", "color": "#666"})],
                    style={**card, "flex": 1, "minWidth": "170px", "marginBottom": 0})


@app.callback(Output("kpis", "children"), Output("flipped", "children"), Output("transitions", "figure"), Input("split", "value"))
def update_overview(split):
    d = df[df["split"] == split]
    wrong = d[~d["correct"]]
    cards = [kpi("Accuracy", f"{acc[split]:.2%}", "clean test set" if split == CLEAN else f"{(acc[split] - acc[CLEAN]) * 100:+.2f} pp vs clean"),
             kpi("Errors", f"{len(wrong):,}", f"of {len(d):,} images"),
             kpi("Avg confidence when wrong", f"{wrong['confidence'].mean():.1%}" if len(wrong) else "-")]

    if split == CLEAN:
        text = "Select a corrupted split to compare its predictions with the clean test set."
        return cards, [html.P(text, style=note)], go.Figure().update_layout(title="Select a corrupted split", height=330)
    if not paired.get(split):
        text = "Image-level comparison is unavailable: row indices and labels do not align with the clean split."
        return cards, [html.P(text, style=note)], transition_figure(split)

    m = paired_rows(split)
    if m.empty:
        text = "Image-level comparison failed its one-to-one index/label validation."
        return cards, [html.P(text, style=note)], transition_figure(split)
    broke = m[m["correct_clean"] & ~m["correct"]]
    fixed = m[~m["correct_clean"] & m["correct"]]
    right_before = m["correct_clean"].sum()
    broken_rate = len(broke) / right_before if right_before else 0.0
    cards.append(kpi("Broken by the corruption", f"{len(broke):,}",
                     f"{broken_rate:.1%} of the images that were right on clean"))
    cards.append(kpi("Fixed by the corruption", f"{len(fixed):,}", "wrong on clean, right now"))

    worst = broke.sort_values("confidence", ascending=False).head(6)
    pairs = []
    for r in worst.itertuples():
        pairs.append(html.Div([tile(CLEAN, r.idx, f"clean: {names.get(int(r.pred_clean), r.pred_clean)}"),
                               html.Div("→", style={"fontSize": "24px", "alignSelf": "center"}),
                               tile(split, r.idx, f"pred: {names.get(int(r.prediction), r.prediction)} ({r.confidence:.0%})")],
                              style={"display": "flex", "gap": "4px", "padding": "6px", "border": "1px solid #eee"}))
    body = [html.P(f"Images classified correctly on clean data but incorrectly after '{split}'. Pairing uses matching row indices and labels; confirm source-image correspondence from the dataset definition. Below are the {len(pairs)} most confident failures (left = clean, right = corrupted).", style=note),
            html.Div(pairs, style={"display": "flex", "flexWrap": "wrap", "gap": "10px"})]
    return cards, body, transition_figure(split)


@app.callback(Output("network", "figure"), Output("pairs", "children"),
              Input("split", "value"), Input("view", "value"), Input("min-count", "value"),
              Input("top", "value"), Input("focus", "value"))
def update_network(split, view, min_count, top, focus):
    return network_figure(split, view, min_count, top, focus), top_confusions_table(split, view, min_count, top, focus)


@app.callback(Output("details", "children"), Input("network", "clickData"), Input("split", "value"))
def show_details(click, split):
    if not click:
        return html.P("Click a circle or an arrow to see details and example photos here.", style=note)
    point = click["points"][0]
    d = df[df["split"] == split]

    if point["curveNumber"] == 1:                       # a sign (circle)
        c = point["customdata"][0]
        e_now = error_by_class.loc[c, split]
        e_clean = error_by_class.loc[c, CLEAN]
        out = d[(d["label"] == c) & ~d["correct"]]["prediction"].value_counts().head(5)
        inc = d[(d["prediction"] == c) & (d["label"] != c)]["label"].value_counts().head(5)
        return html.Div([
            html.H4(short(c, 60)),
            html.P(f"Error rate in {split}: {e_now:.1%}" + ("" if split == CLEAN else f"  (clean test: {e_clean:.1%})")),
            html.B("Mistaken for:"),
            html.Ul([html.Li(f"{short(int(p), 40)}: {n}×") for p, n in out.items()] or [html.Li("nothing")]),
            html.B("Other signs wrongly predicted as this one:"),
            html.Ul([html.Li(f"{short(int(p), 40)}: {n}×") for p, n in inc.items()] or [html.Li("nothing")]),
            html.B("Most confident mistakes of this sign:"),
            mistake_tiles(split, (d["label"] == c) & ~d["correct"]),
            html.H4("Top-5 model outputs for these mistakes"),
            top5_examples(split, (d["label"] == c) & ~d["correct"]),
        ])
    s, t = point["customdata"]                          # an arrow
    return html.Div([
        html.H4("Confusion"),
        html.P(f"{names[s]}  →  predicted as  {names[t]}"),
        html.P(f"{int(((d['label'] == s) & (d['prediction'] == t)).sum())} images in {split}"),
        mistake_tiles(split, (d["label"] == s) & (d["prediction"] == t)),
        html.H4("Top-5 model outputs for these examples"),
        top5_examples(split, (d["label"] == s) & (d["prediction"] == t)),
    ])


@app.callback(Output("reliability", "figure"), Output("conf-hist", "figure"), Input("split", "value"))
def update_confidence(split):
    d = df[df["split"] == split]
    t, ece = calibration(d)
    rel = go.Figure()
    rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "gray"}, name="perfect"))
    rel.add_trace(go.Scatter(x=t["conf"], y=t["acc"], mode="lines+markers", name="model",
                             customdata=t["n"], hovertemplate="confidence %{x:.0%}<br>accuracy %{y:.0%}<br>n=%{customdata}<extra></extra>"))
    rel.update_layout(title=f"Reliability diagram, {split} (ECE {ece:.3f})", xaxis_title="Confidence",
                      yaxis_title="Accuracy", height=380, plot_bgcolor="white")
    hist = go.Figure()
    for ok, name, color in [(True, "correct", "#16a34a"), (False, "wrong", "#dc2626")]:
        v = d[d["correct"] == ok]["confidence"]
        if len(v):
            hist.add_trace(go.Histogram(x=v, name=f"{name} (n={len(v):,})", marker_color=color, opacity=0.7,
                                        xbins={"start": 0, "end": 1, "size": 0.05}, histnorm="probability"))
    hist.update_layout(title=f"Confidence of correct vs wrong predictions, {split}", barmode="overlay",
                       xaxis_title="Confidence", yaxis_title="Share of group", height=380, plot_bgcolor="white")
    return rel, hist


@app.callback(Output("pair-table", "children"), Input("pair-min-count", "value"))
def update_pair_table(min_count):
    t = pair_summary_table(min_count=min_count, top_n=40)
    if t.empty:
        return html.P("No confusion pairs meet this threshold.", style=note)
    disp = pair_table_display(t)
    return dash_table.DataTable(
        id="pair-datatable", data=disp.to_dict("records"),
        columns=[{"name": c, "id": c} for c in disp.columns],
        sort_action="native", row_selectable=False, cell_selectable=True,
        style_cell={"textAlign": "left", "fontSize": "12px"}, style_header={"fontWeight": "bold"},
        style_table={"overflowX": "auto"},
    )


@app.callback(Output("pe-label", "value"), Output("pe-pred", "value"),
              Input("pair-datatable", "active_cell"), Input("pair-min-count", "value"),
              prevent_initial_call=True)
def load_pair_from_table(active_cell, min_count):
    if not active_cell:
        return None, None
    t = pair_summary_table(min_count=min_count, top_n=40)
    row = active_cell["row"]
    if row >= len(t):
        return None, None
    return int(t.iloc[row]["_label"]), int(t.iloc[row]["_pred"])


@app.callback(Output("pe-body", "children"), Input("pe-label", "value"), Input("pe-pred", "value"))
def update_pair_explorer(label, pred):
    if label is None or pred is None or label == pred:
        return html.P("Choose a true sign and a predicted sign (different from each other) to explore, "
                      "or click a row in the table above.", style=note)

    g = pairs_long[(pairs_long["label"] == label) & (pairs_long["prediction"] == pred) & (pairs_long["split"] != CLEAN)]
    ref_split = g.loc[g["rate"].idxmax(), "split"] if len(g) else CLEAN
    n_broke, pct_broke = newly_broken_stats(label, pred, ref_split)
    rev = reverse_rate(label, pred, ref_split)
    med_conf = pair_confidence(label, pred, ref_split)

    kpis = html.Div([
        kpi("Worst corruption for this pair", ref_split),
        kpi("Newly broken by it", f"{n_broke:,}", f"{pct_broke:.1%} of clean-correct '{short(label,20)}' images"),
        kpi("Reverse-direction rate (asymmetry check)", f"{rev:.1%}",
           f"how often '{short(pred,20)}' images get called '{short(label,20)}' under {ref_split}"),
        kpi("Median confidence of this error", f"{med_conf:.1%}" if pd.notna(med_conf) else "-"),
    ], style={"display": "flex", "gap": "10px", "marginBottom": "14px", "flexWrap": "wrap"})

    rate_fig = dcc.Graph(figure=pair_rate_figure(label, pred))

    pt = persistence_table(label, pred, ref_split)
    if pt.empty:
        persistence = html.P("No matched clean/corrupted images available for a persistence check.", style=note)
    else:
        pt_disp = pt.copy()
        pt_disp["% still flipped"] = pt_disp["% still flipped"].map(lambda v: f"{v:.1%}")
        persistence = html.Div([
            html.H4("Do the same images stay flipped under other corruptions?"),
            html.P(f"Images that were correct on clean and became '{short(pred,24)}' under {ref_split}, "
                   f"tracked across every split.", style=note),
            dash_table.DataTable(data=pt_disp.to_dict("records"),
                                 columns=[{"name": c, "id": c} for c in pt_disp.columns],
                                 style_cell={"textAlign": "left", "fontSize": "12px"}, style_header={"fontWeight": "bold"}),
        ])

    rank_fig = top5_rank_figure(label, pred, ref_split)
    rank_block = dcc.Graph(figure=rank_fig) if rank_fig is not None else \
        html.P("Top-5 rank data unavailable in this prediction file (needs top5_predictions/top5_probabilities columns).",
               style=note)

    examples = pair_example_tiles(label, pred, ref_split)

    return html.Div([
        kpis,
        html.Div([html.Div(rate_fig, style={"flex": 1}), html.Div(rank_block, style={"flex": 1})],
                 style={"display": "flex", "gap": "12px"}),
        persistence,
        html.H4("Example images (clean → corrupted)"),
        examples,
    ])


if __name__ == "__main__":
    print(acc.round(4).to_string())
    app.run(debug=False, port=args.port)