import argparse
import io
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from threading import Lock

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / 'results' / 'main'
TABLES = MAIN / 'analysis' / 'tables'
SNAPSHOT = ROOT / 'p3_dashboard_data'
LOCK = Lock()


def records(frame):
    return json.loads(frame.to_json(orient='records'))


def load_data():
    names = ['enrichment.csv', 'summary.csv', 'followup_correlations.csv']
    source = TABLES if all((TABLES / name).is_file() for name in names) else SNAPSHOT
    data, summary, corr = [pd.read_csv(source / name) for name in names]
    summary.loc[summary.n == 1, ['lo', 'hi']] = np.nan
    images = data[['image_id', 'group', 'subset', 'min_size']].drop_duplicates()
    if (MAIN / 'manifest.csv').is_file():
        manifest = pd.read_csv(MAIN / 'manifest.csv')
        images = manifest[['image_id', 'group', 'subset', 'min_size']].drop_duplicates()
    images = images.sort_values('image_id').copy()
    images['has_attention'] = images.image_id.map(lambda i: (MAIN / f'{int(i)}.npz').is_file())
    images['annotated'] = images.image_id.isin(data.image_id)
    return {'enrichment': records(data), 'summary': records(summary),
            'correlations': records(corr), 'images': records(images),
            'source': 'Local results' if source == TABLES else 'Uploaded CSV snapshot',
            'max_layer': int(data.layer.max())}


def attention_image(image_id, layer, mode, overlay):
    path = MAIN / f'{image_id}.npz'
    with np.load(path, allow_pickle=False) as saved:
        maps = saved['attention']
        rgb = saved['rgb']
        logits = saved['logits']
    if not 1 <= layer <= maps.shape[1]:
        raise ValueError('Invalid layer')
    values = maps[:, layer - 1]
    vmax = float(values.max())
    conditions = {'both': [0, 1], 'clean': [0], 'blur': [1]}[mode]
    with LOCK:
        fig, axes = plt.subplots(1, len(conditions), figsize=(4.2 * len(conditions), 4.0),
                                 squeeze=False, layout='constrained')
        try:
            for ax, i in zip(axes[0], conditions):
                h, w = rgb[i].shape[:2]
                ax.imshow(rgb[i])
                heat = ax.imshow(values[i], cmap='magma', alpha=overlay,
                                 extent=(-.5, w-.5, h-.5, -.5),
                                 interpolation='nearest', vmin=0, vmax=vmax)
                pred = int(logits[i].argmax())
                label = {26: 'Traffic Signals', 18: 'General Caution'}.get(pred, f'Class {pred}')
                ax.set_title(f'{"Clean" if i == 0 else "Blurred"} | {label}')
                ax.axis('off')
            fig.colorbar(heat, ax=axes.ravel().tolist(), shrink=.72, label='Spatial rollout weight')
            fig.suptitle(f'Image {image_id} · Rollout depth {layer}')
            buffer = io.BytesIO()
            fig.savefig(buffer, format='png', dpi=140)
            return buffer.getvalue()
        finally:
            plt.close(fig)


class Dashboard(BaseHTTPRequestHandler):
    def send_data(self, data, kind, status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == '/':
                self.send_data((ROOT / 'p3_dashboard.html').read_bytes(), 'text/html; charset=utf-8')
            elif url.path == '/plotly.js':
                self.send_data(PLOTLY, 'application/javascript')
            elif url.path == '/data':
                self.send_data(json.dumps(DATA, allow_nan=False).encode(), 'application/json')
            elif url.path == '/attention':
                q = parse_qs(url.query)
                image_id = int(q['id'][0])
                layer = int(q['layer'][0])
                mode = q.get('mode', ['both'])[0]
                alpha = float(q.get('alpha', ['0.55'])[0])
                if mode not in ('both', 'clean', 'blur') or not 0 <= alpha <= 1:
                    raise ValueError('Invalid display options')
                if image_id not in IMAGE_IDS:
                    raise ValueError('Unknown image ID')
                self.send_data(attention_image(image_id, layer, mode, alpha), 'image/png')
            else:
                self.send_data(b'Not found', 'text/plain', 404)
        except FileNotFoundError:
            self.send_data(b'Saved attention array is missing.', 'text/plain', 404)
        except (ValueError, KeyError, IndexError, OSError) as exc:
            self.send_data(str(exc).encode(), 'text/plain', 400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8050)
    args = parser.parse_args()
    DATA = load_data()
    IMAGE_IDS = {int(row['image_id']) for row in DATA['images']}
    PLOTLY = get_plotlyjs().encode()
    print(f'Open http://127.0.0.1:{args.port} in your browser', flush=True)
    print(f'Data: {DATA["source"]}', flush=True)
    with ThreadingHTTPServer(('127.0.0.1', args.port), Dashboard) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
