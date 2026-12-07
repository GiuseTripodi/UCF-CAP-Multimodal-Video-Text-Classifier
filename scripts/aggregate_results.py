"""
Aggregate CV results into mean ± std tables (Markdown + LaTeX).

  * stage-1 runs: <save_dir>/runs/<run>/fold*/metrics_test*.json
  * stage-2 runs: <save_dir>/runs/<run>/fold*/results.json (seeds averaged within a fold first)
"""
import argparse
import glob
import json
import os

import pandas as pd

METRICS = ['accuracy', 'macro_f1', 'roc_auc', 'pr_auc']


def collect(save_dir):
    rows = []
    for path in glob.glob(os.path.join(save_dir, 'runs', '*', 'fold*', 'metrics_test*.json')):
        run, fold = path.split(os.sep)[-3], int(path.split(os.sep)[-2][4:])
        # metrics_test.json is the 'caption' column (predefined captions; video runs ignore it),
        # metrics_test_<column>.json another caption column, whatever the encoder was trained on
        suffix = os.path.basename(path)[len('metrics_test'):-len('.json')].lstrip('_') or 'caption'
        with open(path) as f:
            m = json.load(f)
        rows.append({'stage': 'encoder', 'model': run, 'setting': suffix, 'fold': fold,
                     **{k: m[k] for k in METRICS}})

    for path in glob.glob(os.path.join(save_dir, 'runs', '*', 'fold*', 'results.json')):
        run, fold = path.split(os.sep)[-3], int(path.split(os.sep)[-2][4:])
        with open(path) as f:
            results = pd.DataFrame(json.load(f))
        means = results.groupby(['setting', 'head'])[METRICS + ['mean_video_gate']].mean().reset_index()
        for _, r in means.iterrows():
            rows.append({'stage': 'fusion', 'model': f'{run}/{r["head"]}', 'setting': r['setting'],
                         'fold': fold, **{k: r[k] for k in METRICS}, 'video_gate': r['mean_video_gate']})
    return pd.DataFrame(rows)


def summarise(df):
    group = df.groupby(['stage', 'setting', 'model'])
    table = group[METRICS].agg(['mean', 'std'])
    table['n_folds'] = group['fold'].nunique()
    if 'video_gate' in df:
        table['video_gate'] = group['video_gate'].mean()
    return table


def fmt(table):
    out = pd.DataFrame(index=table.index)
    for m in METRICS:
        out[m] = [f'{mu:.3f} ± {sd:.3f}' for mu, sd in zip(table[(m, 'mean')], table[(m, 'std')].fillna(0))]
    out['folds'] = table['n_folds']
    if 'video_gate' in table:
        out['video_gate'] = table['video_gate'].map(lambda g: '' if pd.isna(g) else f'{g:.2f}')
    return out


def to_markdown(table):
    try:
        return table.to_markdown()
    except ImportError:  # tabulate not installed
        return table.to_string()


def main(args):
    df = collect(args.save_dir)
    if df.empty:
        print('No results found.')
        return
    table = fmt(summarise(df))
    print(to_markdown(table))

    out_dir = os.path.join(args.save_dir, 'runs')
    df.to_csv(os.path.join(out_dir, 'all_folds.csv'), index=False)
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write(to_markdown(table))
    with open(os.path.join(out_dir, 'summary.tex'), 'w') as f:
        f.write(table.to_latex().replace('±', r'$\pm$'))
    print(f'\nSaved summary to {out_dir}/summary.(md|tex) and per-fold values to all_folds.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Aggregate CV results')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    main(parser.parse_args())
