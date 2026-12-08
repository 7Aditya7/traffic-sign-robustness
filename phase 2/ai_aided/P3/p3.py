import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt
from matplotlib.path import Path as Polygon
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
MODEL = 'kelvinandreas/vit-traffic-sign-GTSRB'
REV = '70d534a2d0c34ee5e35ef62c3939c5cb6b67f9de'
DATA = 'tanganke/gtsrb'
FOCUS = 26
SEED = 2026
GROUPS = ['improved', 'stable_correct', 'degraded', 'persistent_error']
REGIONS = ['symbol', 'border', 'interior', 'background']

def group(a, b):
    return np.select(
        [(a != 26) & (b == 26), (a == 26) & (b == 26), (a == 26) & (b != 26)],
        GROUPS[:3],
        default=GROUPS[3]
    )

def prepare():
    d = pd.read_csv(ROOT / 'phase1_class26.csv')
    a = d[d.blur == 0].set_index('image_id')
    b = d[d.blur == 1].set_index('image_id')
    assert a.index.is_unique and b.index.is_unique and (set(a.index) == set(b.index)) and (len(a) == 180)
    b = b.loc[a.index]
    m = pd.DataFrame({
        'image_id': a.index,
        'true_label': 26,
        'clean_prediction': a.prediction.values,
        'blur_prediction': b.prediction.values,
        'clean_p26': a.p_26.values,
        'blur_p26': b.p_26.values
    })
    m['group'] = group(m.clean_prediction, m.blur_prediction)
    m.to_csv(OUT / 'phase1_transitions.csv', index=False)
    print(m.groupby('group').size())
    return m

def rollout(attentions):
    a = np.asarray(attentions, dtype=np.float64)
    if a.ndim != 4 or a.shape[-1] != a.shape[-2] or (not np.isfinite(a).all()) or (a < 0).any():
        raise ValueError('Invalid attention')
    if not np.allclose(a.sum(-1), 1, atol=0.002):
        raise ValueError('Attention rows not normalized')
    n = a.shape[-1]
    r = np.eye(n)
    maps = []
    for layer in a.mean(1):
        x = layer + np.eye(n)
        x /= x.sum(-1, keepdims=True)
        r = x @ r
        v = r[0, 1:]
        maps.append(v / v.sum() if v.sum() > 0 else np.full(n - 1, np.nan))
    if not np.isfinite(maps).all():
        raise ValueError('No spatial attention mass')
    return np.asarray(maps, dtype=np.float32)

def load():
    import torch
    import transformers
    import datasets
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    ds = datasets.load_dataset(DATA, split='test')
    assert len(ds) == 12630
    proc = AutoImageProcessor.from_pretrained(MODEL, revision=REV, use_fast=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForImageClassification.from_pretrained(MODEL, revision=REV, attn_implementation='eager').to(device).eval()
    c = model.config
    assert c.num_labels == 43 and 'traffic' in c.id2label[26].lower() and ('caution' in c.id2label[18].lower())
    meta = {
        'model': MODEL,
        'revision': REV,
        'dataset': DATA,
        'dataset_fingerprint': ds._fingerprint,
        'phase1_fingerprint': 'ff45d06818947202',
        'device': device,
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'datasets': datasets.__version__,
        'config': c.to_dict(),
        'processor': proc.to_dict(),
        'blur_radius': 1,
        'seed': SEED,
        'python': platform.python_version()
    }
    (OUT / 'metadata.json').write_text(json.dumps(meta, indent=2, default=str))
    print('Device:', device, 'dataset fingerprint:', ds._fingerprint)
    if ds._fingerprint != meta['phase1_fingerprint']:
        print('WARNING: dataset fingerprint differs; compare paired predictions and confirm dataset identity before interpreting results.')
    return (torch, ds, proc, model, device)

def infer(torch, proc, model, device, im, attention=False):
    x = proc(images=im, return_tensors='pt')
    x = {k: v.to(device) for k, v in x.items()}
    with torch.inference_mode():
        o = model(**x, output_attentions=attention)
    logits = o.logits[0].cpu().numpy()
    assert np.isfinite(logits).all()
    maps = None
    if attention:
        if not o.attentions or any((a is None for a in o.attentions)):
            raise RuntimeError('No attention tensors; use eager attention backend')
        maps = rollout(np.stack([a[0].float().cpu().numpy() for a in o.attentions]))
    return (logits, maps, x['pixel_values'][0].cpu().numpy())

def probabilities(z):
    p = np.exp(z - z.max())
    return p / p.sum()

def extract(pilot=False):
    old = prepare()
    torch, ds, proc, model, device = load()
    rows = []
    candidates = old.groupby('group', group_keys=False).sample(n=3, random_state=SEED) if pilot else old
    folder = OUT / ('pilot' if pilot else 'main')
    folder.mkdir(exist_ok=True)
    for row in candidates.itertuples():
        item = ds[int(row.image_id)]
        assert item['label'] == 26
        im = item['image'].convert('RGB')
        zs = []
        for rad in [0, 1]:
            v = im if rad == 0 else im.filter(ImageFilter.GaussianBlur(1))
            z, _, _ = infer(torch, proc, model, device, v)
            zs.append(z)
        a, b = zs
        pa, pb = (probabilities(a), probabilities(b))
        rows.append(dict(
            image_id=row.image_id,
            true_label=26,
            clean_prediction=int(a.argmax()),
            blur_prediction=int(b.argmax()),
            clean_p26=float(pa[26]),
            blur_p26=float(pb[26]),
            clean_margin26=float(a[26] - np.delete(a, 26).max()),
            blur_margin26=float(b[26] - np.delete(b, 26).max()),
            width=im.width,
            height=im.height,
            min_size=min(im.size),
            phase1_match=bool(a.argmax() == row.clean_prediction and b.argmax() == row.blur_prediction)
        ))
    m = pd.DataFrame(rows)
    m['group'] = group(m.clean_prediction, m.blur_prediction)
    m.to_csv(folder / 'transitions.csv', index=False)
    if not m.phase1_match.all():
        print('WARNING: Phase I prediction mismatches:', (~m.phase1_match).sum())
    print(m.groupby('group').size())
    print('Class26 accuracy:', (m.clean_prediction == 26).mean(), (m.blur_prediction == 26).mean())
    sample = pd.concat([g.sample(n=min(len(g), 9 if name == 'degraded' else 17), random_state=SEED) for name, g in m.groupby('group')]).sort_values('image_id') if not pilot else m
    sample = sample.copy()
    sample['subset'] = 'explore'
    if not pilot:
        for _, g in sample.groupby('group'):
            ids = g.sample(n=max(1, round(len(g) * 0.3)), random_state=SEED + 1).index
            sample.loc[ids, 'subset'] = 'confirm'
    if not pilot and any((folder / 'masks').glob('*.npz')):
        previous = pd.read_csv(folder / 'manifest.csv')
        columns = ['image_id', 'group', 'subset', 'width', 'height']
        if not sample[columns].reset_index(drop=True).equals(previous[columns].reset_index(drop=True)):
            raise RuntimeError('Sample changed. Keep existing results and masks.')
        if ds._fingerprint != 'ff45d06818947202':
            raise RuntimeError('Dataset fingerprint changed. Keep existing results and masks.')
    sample.to_csv(folder / 'manifest.csv', index=False)
    for k, row in enumerate(sample.itertuples(), 1):
        im = ds[int(row.image_id)]['image'].convert('RGB')
        maps = []
        logits = []
        displays = []
        inputs = []
        for rad in [0, 1]:
            v = im if rad == 0 else im.filter(ImageFilter.GaussianBlur(1))
            z, r, x = infer(torch, proc, model, device, v, True)
            zz, _, _ = infer(torch, proc, model, device, v)
            if not np.allclose(z, zz, rtol=0.0001, atol=0.0001):
                raise RuntimeError('Attention-enabled inference changed logits')
            h, w = x.shape[-2:]
            ps = model.config.patch_size
            ph, pw = (ps, ps) if isinstance(ps, int) else ps
            gh, gw = (h // ph, w // pw)
            assert h % ph == w % pw == 0 and r.shape[-1] == gh * gw and (r.shape[0] == model.config.num_hidden_layers)
            img = x.transpose(1, 2, 0).copy()
            if proc.do_normalize:
                img = img * np.asarray(proc.image_std) + np.asarray(proc.image_mean)
            if not proc.do_rescale:
                img = img / 255
            displays.append(np.clip(img, 0, 1))
            inputs.append(x)
            maps.append(r.reshape(-1, gh, gw))
            logits.append(z)
        np.savez_compressed(
            folder / f'{row.image_id}.npz',
            attention=np.asarray(maps),
            logits=np.asarray(logits),
            rgb=np.asarray(displays),
            pixel_values=np.asarray(inputs),
            image_id=row.image_id,
            grid=np.array([gh, gw]),
            patch_ranking=np.argsort(-np.asarray(maps)[:, -1].reshape(2, -1), axis=1, kind='stable')
        )
        print(f'{k}/{len(sample)} image {row.image_id}', flush=True)
    print('Saved paired attention arrays and P4 inputs:', folder)

def region_masks(shape, outer, inner, symbol):
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    inside = lambda p: Polygon(p).contains_points(pts).reshape(h, w)
    o = inside(outer)
    i = inside(inner) & o
    s = inside(symbol) & i
    masks = np.stack([s, o & ~i, i & ~s, ~o])
    assert np.all(masks.sum(0) == 1)
    if not masks.reshape(4, -1).any(1).all():
        raise ValueError('Empty region: redraw polygons')
    return masks

def annotate(review_existing=False):
    from matplotlib.widgets import Button
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Polygon as Patch
    folder = OUT / 'main'
    m = pd.read_csv(folder / 'manifest.csv')
    dest = folder / 'masks'
    dest.mkdir(exist_ok=True)
    labels = ['Outer triangle', 'Inner triangle', 'Symbol']
    limits = [3, 3, 4]
    colors = ['orange', 'lime', 'cyan']
    cmap = ListedColormap(['#3089db', '#e5a331', '#49b58b', '#a84a50'])
    for number, row in enumerate(m.itertuples(), 1):
        f = dest / f'{row.image_id}.npz'
        jf = f.with_suffix('.json')
        if review_existing and (not f.exists()):
            continue
        if f.exists() and (not review_existing):
            continue
        with np.load(folder / f'{row.image_id}.npz') as data:
            rgb = data['rgb'][0].copy()
        h, w = rgb.shape[:2]
        points = []
        decision = None
        fig, (ax, preview) = plt.subplots(1, 2, figsize=(11, 6))
        fig.subplots_adjust(bottom=0.2, top=0.83)
        status = fig.text(0.5, 0.12, '', ha='center')

        def polygons():
            return [np.asarray(points[a:b], float) for a, b in [(0, 3), (3, 6), (6, 10)]]

        def valid():
            if len(points) != 10:
                return None
            p = polygons()
            for q in p:
                edges = np.roll(q, -1, axis=0) - q
                nxt = np.roll(edges, -1, axis=0)
                cross = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
                if not (np.all(cross > 1e-06) or np.all(cross < -1e-06)):
                    return None
            for parent, child in zip(p, p[1:]):
                if not Polygon(parent).contains_points(child, radius=0).all():
                    return None
            try:
                return region_masks((h, w), *p)
            except (ValueError, AssertionError):
                return None

        def draw():
            ax.clear()
            preview.clear()
            ax.imshow(rgb)
            preview.imshow(rgb)
            n = len(points)
            stage = 0 if n < 3 else 1 if n < 6 else 2
            for j, p in enumerate(polygons()):
                if not len(p):
                    continue
                if len(p) >= 2:
                    ax.plot(*np.vstack([p, p[0]] if len(p) == limits[j] else [p]).T, color=colors[j], lw=2)
                ax.scatter(p[:, 0], p[:, 1], c=colors[j], s=28, edgecolors='black')
            if n < 10:
                offset = [0, 3, 6][stage]
                ax.set_title(f'{labels[stage]}: click {n - offset + 1}/{limits[stage]}', color=['#b36b00', '#258032', '#008799'][stage])
                status.set_text(f'{n}/10 clicks | corners in boundary order | right-click or Backspace to undo')
            else:
                ax.set_title('All boundaries drawn')
                status.set_text('Check preview, then Accept (Enter) or Undo / Reset.')
            masks = valid()
            preview.set_title('Four-region preview' if masks is not None else 'Invalid geometry — undo or reset' if n == 10 else 'Preview appears after 10 clicks')
            if masks is not None:
                preview.imshow(
                    masks.argmax(0),
                    alpha=0.42,
                    cmap=cmap,
                    vmin=0,
                    vmax=3,
                    interpolation='nearest'
                )
            for a in (ax, preview):
                a.set_xlim(-0.5, w - 0.5)
                a.set_ylim(h - 0.5, -0.5)
            fig.suptitle(f'{number}/{len(m)} | ID {row.image_id}\nOuter: orange | Inner: green | Symbol: cyan')
            fig.canvas.draw_idle()

        def undo():
            if points:
                points.pop()
                draw()

        def reset():
            points.clear()
            draw()

        def click(e):
            if e.inaxes != ax:
                return
            if e.button == 3:
                undo()
                return
            if e.button == 1 and e.xdata is not None and (len(points) < 10):
                toolbar = getattr(fig.canvas, 'toolbar', None)
                if toolbar is not None and getattr(toolbar, 'mode', ''):
                    return
                points.append([float(np.clip(e.xdata, 0, w - 1)), float(np.clip(e.ydata, 0, h - 1))])
                draw()

        def decide(action):
            nonlocal decision
            if action == 'accept' and valid() is None:
                status.set_text('Cannot save: finish all 10 clicks and correct invalid polygons.')
                fig.canvas.draw_idle()
                return
            decision = action
            plt.close(fig)

        def key(e):
            if e.key in ('backspace', 'ctrl+z'):
                undo()
            elif e.key == 'r':
                reset()
            elif e.key == 'enter':
                decide('accept')
            elif e.key == 'escape':
                decide('quit')
        buttons = []
        for i, (label, cb) in enumerate([
            ('Undo', lambda e: undo()),
            ('Reset', lambda e: reset()),
            ('Accept', lambda e: decide('accept')),
            ('Skip', lambda e: decide('skip')),
            ('Quit', lambda e: decide('quit'))
        ]):
            b = Button(fig.add_axes([0.07 + i * 0.175, 0.035, 0.15, 0.06]), label)
            b.on_clicked(cb)
            buttons.append(b)
        fig.canvas.mpl_connect('button_press_event', click)
        fig.canvas.mpl_connect('key_press_event', key)
        draw()
        plt.show(block=True)
        if decision == 'accept':
            masks = valid()
            np.savez_compressed(f, masks=masks, regions=REGIONS)
            jf.write_text(json.dumps({**dict(zip(['outer', 'inner', 'symbol'], [p.tolist() for p in polygons()])), 'method': 'manual_single_window', 'manual_correction': True, 'verified': True}, indent=2))
            print('Accepted:', row.image_id, flush=True)
        elif decision == 'skip':
            if f.exists():
                import time
                backup = dest / 'rejected' / str(time.time_ns())
                backup.mkdir(parents=True)
                f.replace(backup / f.name)
                if jf.exists():
                    jf.replace(backup / jf.name)
            print('Skipped:', row.image_id, flush=True)
        else:
            print('Stopped. Accepted masks saved; rerun annotate to resume.')
            break

def enrichment(maps, masks):
    gh, gw = maps.shape[-2:]
    _, h, w = masks.shape
    assert h % gh == w % gw == 0
    frac = masks.reshape(4, gh, h // gh, gw, w // gw).mean((2, 4))
    area = frac.mean((1, 2))
    assert np.all(area > 0)
    return np.einsum('...ij,rij->...r', maps, frac) / area

def ci(x):
    x = np.asarray(x)
    if len(x) == 1:
        return float(x[0]), np.nan, np.nan
    rng = np.random.default_rng(SEED)
    boot = rng.choice(x, (2000, len(x)), replace=True).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return (float(x.mean()), float(lo), float(hi))

def analyze():
    folder = OUT / 'main'
    m = pd.read_csv(folder / 'manifest.csv')
    rows = []
    examples = []
    figures = folder / 'analysis' / 'figures'
    tables = folder / 'analysis' / 'tables'
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    for row in m.itertuples():
        data = np.load(folder / f'{row.image_id}.npz')
        mask = folder / 'masks' / f'{row.image_id}.npz'
        if not mask.exists():
            continue
        e = enrichment(data['attention'], np.load(mask)['masks'])
        for l in range(e.shape[1]):
            for i, region in enumerate(REGIONS):
                rows.append(dict(
                    image_id=row.image_id,
                    group=row.group,
                    subset=row.subset,
                    layer=l + 1,
                    region=region,
                    clean=e[0, l, i],
                    blur=e[1, l, i],
                    delta=e[1, l, i] - e[0, l, i],
                    min_size=row.min_size,
                    margin_delta=row.blur_margin26 - row.clean_margin26
                ))
        examples.append(row)
    if not rows:
        raise RuntimeError('No verified masks. Run annotate first.')
    d = pd.DataFrame(rows)
    d.to_csv(tables / 'enrichment.csv', index=False)
    print('Annotated sample counts:', d[['image_id', 'group', 'subset']].drop_duplicates().groupby(['group', 'subset']).size())
    summaries = []
    for (subset, g, l, r), s in d.groupby(['subset', 'group', 'layer', 'region']):
        mean, lo, hi = ci(s.delta)
        summaries.append(dict(
            subset=subset,
            group=g,
            layer=l,
            region=r,
            n=len(s),
            mean_delta=mean,
            lo=lo,
            hi=hi
        ))
    stat = pd.DataFrame(summaries)
    stat.to_csv(tables / 'summary.csv', index=False)
    groups = GROUPS
    labels = [g.replace('_', ' ') for g in groups]
    regions = REGIONS
    colors = ['tab:orange', 'tab:red', 'tab:blue', 'tab:green']
    data = d
    summary = stat
    last_layer = data.layer.max()
    rng = np.random.default_rng(2026)

    for subset in ["explore", "confirm"]:
        fig, axes = plt.subplots(1, 4, figsize=(13, 4.5))
        for ax, region in zip(axes, regions):
            counts = []
            for i, group in enumerate(groups):
                points = data[(data.subset == subset) & (data.group == group)
                              & (data.layer == last_layer) & (data.region == region)]
                stat = summary[(summary.subset == subset) & (summary.group == group)
                               & (summary.layer == last_layer) & (summary.region == region)]
                counts.append(len(points))
                if points.empty:
                    continue
                jitter = rng.uniform(-0.15, 0.15, len(points))
                ax.scatter(i + jitter, points.delta, color=colors[i], alpha=0.65, s=24)
                row = stat.iloc[0]
                if row.n > 1:
                    ax.vlines(i, row.lo, row.hi, color="black", linewidth=1.5)
                    ax.hlines([row.lo, row.hi], i - 0.07, i + 0.07, color="black")
                ax.scatter(i, row.mean_delta, marker="D", s=42, color="black", zorder=4)
            ax.axhline(0, color="gray", linestyle="--", linewidth=1)
            ax.set_title(region.capitalize())
            ax.set_xticks(range(len(groups)), [f"{name}\n(n={n})" for name, n in zip(labels, counts)],
                          rotation=35, ha="right")
            ax.set_xlim(-0.4, 3.4)
            ax.set_ylabel("Blur − clean enrichment")
        fig.suptitle(f"Final-layer attention redistribution — {subset} (95% bootstrap intervals; n > 1)")
        fig.tight_layout()
        fig.savefig(figures / f"regions_{subset}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    for subset in ["explore", "confirm"]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, region in zip(axes, ["symbol", "background"]):
            for group, label, color in zip(groups, labels, colors):
                rows = summary[(summary.subset == subset) & (summary.group == group)
                               & (summary.region == region)].sort_values("layer")
                if rows.empty:
                    continue
                n = int(rows.n.iloc[0])
                ax.plot(rows.layer, rows.mean_delta, color=color,
                        linestyle="--" if n == 1 else "-", label=f"{label} (n={n})")
                if n > 1:
                    ax.fill_between(rows.layer.to_numpy(), rows.lo.to_numpy(),
                                    rows.hi.to_numpy(), color=color, alpha=0.12)
            ax.axhline(0, color="gray", linestyle=":")
            ax.set(title=region.capitalize(), xlabel="Rollout depth",
                   ylabel="Blur − clean enrichment")
            ax.set_xticks(range(1, int(last_layer) + 1))
            ax.legend(fontsize=8)
        fig.suptitle(f"Attention redistribution across layers — {subset}")
        fig.tight_layout()
        fig.savefig(figures / f"layers_{subset}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    chosen = []
    for g in GROUPS:
        t = sorted([r for r in examples if r.group == g], key=lambda r: (r.min_size, r.image_id))
        if t:
            chosen.append(t[len(t) // 2])
    fig, axes = plt.subplots(len(chosen), 4, figsize=(10, 2.5 * len(chosen)), squeeze=False)
    for i, r in enumerate(chosen):
        z = np.load(folder / f'{r.image_id}.npz')
        a = z['attention'][:, -1]
        vmax = a.max()
        for j in range(2):
            axes[i, j * 2].imshow(z['rgb'][j])
            axes[i, j * 2].set_title(f"{r.group}\nID {r.image_id}, pred {z['logits'][j].argmax()}")
            axes[i, j * 2 + 1].imshow(z['rgb'][j])
            axes[i, j * 2 + 1].imshow(
                a[j],
                extent=(-0.5, z['rgb'].shape[2] - 0.5, z['rgb'].shape[1] - 0.5, -0.5),
                alpha=0.55,
                cmap='magma',
                vmin=0,
                vmax=vmax,
                interpolation='nearest'
            )
            axes[i, j * 2 + 1].set_title('Clean rollout' if j == 0 else 'Blur rollout')
        for ax in axes[i]:
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(figures / 'examples.png', dpi=180)
    plt.close(fig)
    print('Figures:', figures)
    print('Tables:', tables)
    print('Inspect missing masks before drawing conclusions.')

def followup():
    folder = OUT / 'main' / 'analysis'
    tables = folder / 'tables'
    figures = folder / 'figures'
    source = tables / 'enrichment.csv'
    if not source.exists():
        raise FileNotFoundError('Run python p3.py analyze first.')
    d = pd.read_csv(source)
    last = d.layer.max()
    d = d[(d.layer == last) & (d.region == 'symbol')].copy()
    if d.empty or d.image_id.duplicated().any():
        raise ValueError('Expected one final-layer symbol row per image')
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=['delta', 'margin_delta', 'min_size'])
    if d.empty:
        raise ValueError('No valid paired measurements')

    def rho(x, y):
        x = pd.Series(x).rank().to_numpy()
        y = pd.Series(y).rank().to_numpy()
        if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])
    rows = []
    colors = dict(zip(GROUPS, ['tab:orange', 'tab:red', 'tab:blue', 'tab:green']))
    for key, xcol, xlabel in [('margin', 'delta', 'Change in symbol enrichment (blur − clean)'), ('size', 'min_size', 'Original shortest image side (pixels)')]:
        ycol = 'margin_delta' if key == 'margin' else 'delta'
        ylabel = 'Change in class-26 logit margin (blur − clean)' if key == 'margin' else 'Change in symbol enrichment (blur − clean)'
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
        for ax, subset in zip(axes, ['explore', 'confirm']):
            sub = d[d.subset == subset]
            for name in ['all'] + GROUPS:
                g = sub if name == 'all' else sub[sub.group == name]
                n = len(g)
                r = rho(g[xcol], g[ycol])
                lo = hi = np.nan
                if n >= 8 and np.isfinite(r):
                    rng = np.random.default_rng(SEED)
                    x = g[xcol].to_numpy()
                    y = g[ycol].to_numpy()
                    boot = []
                    for _ in range(2000):
                        idx = rng.integers(0, n, n)
                        v = rho(x[idx], y[idx])
                        if np.isfinite(v):
                            boot.append(v)
                    if len(boot) >= 1900:
                        lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(dict(
                    analysis=key,
                    subset=subset,
                    group=name,
                    n=n,
                    spearman_rho=r,
                    ci_lo=lo,
                    ci_hi=hi,
                    note='descriptive; outcome-stratified sample'
                ))
                if name != 'all' and n:
                    ax.scatter(g[xcol], g[ycol], s=35, alpha=0.8, color=colors[name], label=f'{name} (n={n})')
                if name == 'all':
                    ax.set_title(f'{subset}: n={n}, Spearman rho={r:.2f}' if np.isfinite(r) else f'{subset}: n={n}, rho unavailable')
            ax.axhline(0, color='gray', ls='--', lw=1)
            if key == 'margin':
                ax.axvline(0, color='gray', ls='--', lw=1)
            ax.set_xlabel(xlabel)
            ax.legend(fontsize=7, loc='best')
        axes[0].set_ylabel(ylabel)
        fig.suptitle('Symbol attention redistribution and classification evidence' if key == 'margin' else 'Original image size and symbol attention redistribution')
        fig.tight_layout()
        fig.savefig(figures / f'followup_{key}.png', dpi=180)
        plt.close(fig)
    result = pd.DataFrame(rows)
    result.to_csv(tables / 'followup_correlations.csv', index=False)
    print(result.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    print('Saved follow-up figures and correlation table. Associations are descriptive, not causal.')
    print('Overall correlations are conditional on the outcome-stratified, annotated sample; check within-group results and small sample sizes.')
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'pilot', 'extract', 'annotate', 'analyze', 'followup'])
    p.add_argument('--review-existing', action='store_true')
    a = p.parse_args()
    {
        'prepare': prepare,
        'pilot': lambda: extract(True),
        'extract': extract,
        'annotate': lambda: annotate(a.review_existing),
        'analyze': analyze,
        'followup': followup
    }[a.stage]()
if __name__ == '__main__':
    main()
