"""
In-context fusion ablation (scripts/zero_shot_vlm.py --conditions ...): summary of the VLM runs.

1. Macro-F1 / accuracy, mean ± std over the 5 CV test folds, for every condition, next to the
   trained fusion heads (fusion_clip_l14) for reference.
2. Caption dominance: on clips where the VLM's video-only and caption-only answers disagree, the
   share of clips where the video + caption answer follows the caption, follows the video, or neither.
3. Per-class F1 (pooled over folds) for the main conditions.

Usage: python scripts/vlm_context_analysis.py [--prefix zeroshot_qwen7b] [--out_dir data/vlm]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.make_paper_assets import write_table

CAPTIONS = [('none', 'No caption'), ('generated', 'Generated'), ('human', 'Predefined'),
            ('masked_human', 'Predefined, class words masked')]


def predictions(runs, run):
    df = pd.read_csv(os.path.join(runs, run, 'predictions.csv')).set_index('videoID')
    classes = list(df.columns[1:])
    return df['label'], pd.Series(np.array(classes)[df[classes].values.argmax(1)], index=df.index)


def fold_metrics(runs, run, pattern):
    vals = []
    for k in range(5):
        m = json.load(open(os.path.join(runs, run, f'fold{k}', pattern)))
        vals.append((m['accuracy'], m['macro_f1']))
    return np.array(vals)


def trained(runs, setting, head):
    vals = []
    for k in range(5):
        rows = [r for r in json.load(open(os.path.join(runs, 'fusion_clip_l14', f'fold{k}', 'results.json')))
                if r['setting'] == setting and r['head'] == head]
        vals.append((np.mean([r['accuracy'] for r in rows]), np.mean([r['macro_f1'] for r in rows])))
    return np.array(vals)


def fmt(v):
    return f'{v.mean():.3f} $\\pm$ {v.std(ddof=1):.3f}'


def main(args):
    runs = os.path.join(args.save_dir, 'runs')
    os.makedirs(args.out_dir, exist_ok=True)
    run = lambda inp, cap: f'{args.prefix}_{inp}_{cap}'

    rows = []
    for cap, name in CAPTIONS:
        row = {'Caption': name}
        for inp, col in [('video', 'VLM: frames + caption'), ('text', 'VLM: caption only')]:
            path = os.path.join(runs, run(inp, cap))
            row[col] = fmt(fold_metrics(runs, run(inp, cap), 'metrics_test_zeroshot.json')[:, 1]) \
                if os.path.exists(path) else '--'
        ref = {'none': ('human', 'video'), 'generated': ('generated', 'add'), 'human': ('human', 'add')}.get(cap)
        row['Trained fusion (CLIP + DistilBERT)'] = fmt(trained(runs, *ref)[:, 1]) if ref else '--'
        rows.append(row)
    table = pd.DataFrame(rows)
    write_table(table, 'vlm_in_context',
                'In-context fusion with Qwen2.5-VL-7B (zero-shot, 16 frames, the caption written into the prompt) '
                'against trained embedding-level fusion. Macro-F1, mean $\\pm$ std over the five test folds.',
                'tab:vlm_in_context', args.out_dir)
    print(table.to_string(index=False))

    # Caption dominance
    rows = []
    for cap, name in CAPTIONS[1:]:
        y, video = predictions(runs, run('video', 'none'))
        _, text = predictions(runs, run('text', cap))
        _, both = predictions(runs, run('video', cap))
        text, both = text.loc[video.index], both.loc[video.index]
        disagree = video != text
        d = both[disagree]
        rows.append({'Caption': name, 'Disagree (\\%)': f'{100 * disagree.mean():.1f}',
                     'Follows caption (\\%)': f'{100 * (d == text[disagree]).mean():.1f}',
                     'Follows frames (\\%)': f'{100 * (d == video[disagree]).mean():.1f}',
                     'Neither (\\%)': f'{100 * ((d != text[disagree]) & (d != video[disagree])).mean():.1f}',
                     'Caption right, frames wrong: combined right (\\%)':
                         f'{100 * (both[disagree & (text == y) & (video != y)] == y[disagree & (text == y) & (video != y)]).mean():.1f}',
                     'Frames right, caption wrong: combined right (\\%)':
                         f'{100 * (both[disagree & (video == y) & (text != y)] == y[disagree & (video == y) & (text != y)]).mean():.1f}'})
    dom = pd.DataFrame(rows)
    write_table(dom, 'vlm_caption_dominance',
                'Which input the VLM follows: clips where its frames-only and caption-only answers disagree, and '
                'the answer it gives when it sees both.', 'tab:vlm_caption_dominance', args.out_dir, wide=True)
    print(dom.to_string(index=False))

    # Per-class F1
    per_class = {}
    for inp, cap in [('video', 'none'), ('video', 'generated'), ('text', 'generated'), ('video', 'human'),
                     ('text', 'human'), ('video', 'masked_human')]:
        y, p = predictions(runs, run(inp, cap))
        classes = sorted(y.unique())
        per_class[f'{inp}:{cap}'] = pd.Series(f1_score(y, p, labels=classes, average=None), index=classes)
    per_class = pd.DataFrame(per_class).round(3)
    per_class.to_csv(os.path.join(args.out_dir, 'vlm_per_class_f1.csv'))
    print(per_class.to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarise the in-context VLM fusion ablation')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    parser.add_argument('--prefix', default='zeroshot_qwen7b')
    parser.add_argument('--out_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data', 'vlm'))
    main(parser.parse_args())
