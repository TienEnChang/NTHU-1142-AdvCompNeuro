"""Plot CartPole-v1 AD baseline vs LIF-AD training curves.

Reads TensorBoard event files from the two training runs and writes:
  - a combined long-form scalar CSV
  - a two-panel PNG matching the CartPole return/loss figure style
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)
from tensorflow.python.framework.errors_impl import DataLossError
from tensorflow.python.summary.summary_iterator import summary_iterator


DEFAULT_AD_LOG_DIR = (
    'logs/V1-CartPole-Paper-AD-baseline/batch_512_lr_0.00025_ctx_10')
DEFAULT_LIF_AD_LOG_DIR = (
    'logs/V1-CartPole-Paper-LIF-AD/batch_512_lr_0.00025_ctx_10')

METRICS = {
    'avg_reward': 'episode.avg_reward',
    'avg_loss': 'average.loss',
}


def scalar_value(summary_value):
    if summary_value.HasField('simple_value'):
        return float(summary_value.simple_value)
    if summary_value.HasField('tensor'):
        arr = tf.make_ndarray(summary_value.tensor)
        return float(np.asarray(arr).reshape(()))
    return None


def read_event_scalars(log_dir, variant, max_step=None):
    rows = []
    log_path = Path(log_dir)
    event_files = sorted(log_path.glob('events.out.tfevents.*'))
    if not event_files:
        raise RuntimeError('No TensorBoard event files found in %s' % log_dir)

    for event_file in event_files:
        try:
            for event in summary_iterator(str(event_file)):
                if max_step is not None and event.step > max_step:
                    continue
                for value in event.summary.value:
                    for metric, tag_suffix in METRICS.items():
                        if value.tag.endswith('/' + tag_suffix):
                            val = scalar_value(value)
                            if val is not None and np.isfinite(val):
                                rows.append({
                                    'variant': variant,
                                    'metric': metric,
                                    'step': int(event.step),
                                    'value': val,
                                })
        except DataLossError as exc:
            print('[warn] skipping truncated tail in %s: %s' % (event_file, exc))
    return dedupe_rows(rows)


def dedupe_rows(rows):
    latest = {}
    for row in rows:
        latest[(row['variant'], row['metric'], row['step'])] = row
    return sorted(latest.values(), key=lambda r: (r['variant'], r['metric'], r['step']))


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['variant', 'metric', 'step', 'value'])
        writer.writeheader()
        writer.writerows(rows)


def rows_for(rows, variant, metric):
    selected = [r for r in rows if r['variant'] == variant and r['metric'] == metric]
    selected.sort(key=lambda r: r['step'])
    return (
        np.asarray([r['step'] for r in selected], dtype=np.float32) / 1000.0,
        np.asarray([r['value'] for r in selected], dtype=np.float32),
    )


def require_metric(rows, variant, metric):
    x, y = rows_for(rows, variant, metric)
    if len(x) == 0:
        raise RuntimeError('No %s scalars found for %s' % (metric, variant))
    return x, y


def plot(rows, output_png):
    variants = [
        ('AD baseline', '#2f6fb3'),
        ('LIF-AD', '#c35a1e'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 4.8))

    ax = axes[0]
    for label, color in variants:
        x, y = require_metric(rows, label, 'avg_reward')
        ax.plot(x, y, color=color, linewidth=2.2, label=label)
    ax.axhline(500, color='gray', linestyle='--', linewidth=1.1, alpha=0.8)
    ax.set_title('Average Return')
    ax.set_xlabel('step (k)')
    ax.set_ylabel('return')
    ax.set_xlim(left=0)
    ax.set_ylim(0, 510)
    ax.grid(True, alpha=0.28)
    ax.legend(loc='upper left')

    ax = axes[1]
    for label, color in variants:
        x, y = require_metric(rows, label, 'avg_loss')
        ax.plot(x, y, color=color, linewidth=2.2, label=label)
    ax.set_title('Average TD Loss')
    ax.set_xlabel('step (k)')
    ax.set_ylabel('loss')
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.28)

    fig.tight_layout()
    Path(output_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Plot CartPole-v1 AD baseline vs LIF-AD return/loss curves.')
    parser.add_argument('--ad_log_dir', default=DEFAULT_AD_LOG_DIR,
                        help='TensorBoard log dir for --model_type ad_baseline')
    parser.add_argument('--lif_ad_log_dir', default=DEFAULT_LIF_AD_LOG_DIR,
                        help='TensorBoard log dir for --model_type lif_ad')
    parser.add_argument('--output_dir', default='v1_result/cartpole_ad_vs_lif_ad_analysis')
    parser.add_argument('--max_step', type=int, default=600000)
    args = parser.parse_args()

    rows = []
    rows.extend(read_event_scalars(args.ad_log_dir, 'AD baseline', args.max_step))
    rows.extend(read_event_scalars(args.lif_ad_log_dir, 'LIF-AD', args.max_step))

    out_dir = Path(args.output_dir)
    csv_path = out_dir / 'cartpole_ad_vs_lif_ad_train_scalars.csv'
    png_path = out_dir / 'cartpole_ad_vs_lif_ad_return_loss.png'
    write_csv(csv_path, rows)
    plot(rows, png_path)
    print('[done] wrote:', os.path.abspath(csv_path))
    print('[done] wrote:', os.path.abspath(png_path))


if __name__ == '__main__':
    main()
