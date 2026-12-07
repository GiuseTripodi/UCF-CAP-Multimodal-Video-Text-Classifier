"""
Build every table and figure used in the paper from the experiment outputs.

Tables  -> paper/tables/<name>.tex (booktabs) and <name>.md
Figures -> paper/figures/<name>.pdf (for LaTeX) and <name>.png (preview)

All numbers are mean ± std over the 5 grouped CV folds; stage-2 heads are first
averaged over their 3 seeds inside each fold. Runs that have not finished yet
are skipped, so the script can be re-run as results arrive.
"""
import argparse
import glob
import json
import os
import re
import sys

import matplotlib
import matplotlib.ticker
import matplotlib.patches
import matplotlib.lines
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.aggregate_results import collect

METRICS = ['accuracy', 'macro_f1', 'roc_auc', 'pr_auc']
METRIC_NAMES = {'accuracy': 'Acc.', 'macro_f1': 'Macro-F1', 'roc_auc': 'ROC-AUC', 'pr_auc': 'PR-AUC'}

# Fusion run of each video backbone (all use the DistilBERT text runs)
BACKBONES = {
    'fusion': 'TimeSformer (fine-tuned)',
    'fusion_videomae': 'VideoMAE (frozen)',
    'fusion_siglip': 'SigLIP (frozen)',
    'fusion_clip_l14': 'CLIP ViT-L/14 (frozen)',
}
MAIN = 'fusion_clip_l14'
TEXT_ENCODERS = {
    'fusion_clip_l14': 'DistilBERT',
    'fusion_clip_roberta-base': 'RoBERTa-base',
    'fusion_clip_deberta-v3-base': 'DeBERTa-v3-base',
    'fusion_clip_all-mpnet-base-v2': 'MPNet (all-mpnet-base-v2)',
}
# Caption conditions as (setting, head) of a fusion run
CONDITIONS = {'No caption': ('human', 'video'), 'Generated': ('generated', 'add'), 'Predefined': ('human', 'add')}

# Validated categorical slots (dataviz reference palette, light): none / generated / predefined
# Ordinal one-hue ramp (light -> dark = less -> more caption information); validated with the dataviz ordinal checks
COLORS = {'No caption': '#86b6ef', 'Generated': '#2a78d6', 'Predefined': '#104281'}
SINGLE = '#2a78d6'   # one-series figures use the mid step of the ramp
INK, INK_2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    'seq_blue', ['#f4f8fe', '#cde2fb', '#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b'])


# ----------------------------------------------------------------------------- data access

class Results:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.runs = os.path.join(save_dir, 'runs')
        self.folds = collect(save_dir)
        self.clips = pd.read_csv(os.path.join(save_dir, 'UcfCap', 'splits', 'clips.csv'))
        self.classes = sorted(self.clips['label'].unique())

    def fusion(self, run, setting, head):
        """Per-fold metrics (seed-averaged) of a stage-2 head, or None if missing."""
        rows = self.folds[(self.folds['stage'] == 'fusion') & (self.folds['model'] == f'{run}/{head}')
                          & (self.folds['setting'] == setting)]
        return rows if len(rows) == 5 else None

    def zero_shot(self):
        rows = self.folds[self.folds['setting'] == 'zeroshot']
        return rows if len(rows) == 5 else None

    def fusion_details(self, run, setting, head):
        """Per-class F1 (mean over folds) and summed confusion matrix (mean over seeds)."""
        per_class, confusion = [], 0
        for path in sorted(glob.glob(os.path.join(self.runs, run, 'fold*', 'results.json'))):
            with open(path) as f:
                rows = [r for r in json.load(f) if r['setting'] == setting and r['head'] == head]
            per_class.append(pd.DataFrame([r['per_class_f1'] for r in rows]).mean())
            confusion = confusion + np.mean([r['confusion_matrix'] for r in rows], axis=0)
        return pd.DataFrame(per_class).mean(), np.asarray(confusion)

    def zero_shot_details(self):
        per_class, confusion = [], 0
        for path in sorted(glob.glob(os.path.join(self.runs, 'zeroshot_*', 'fold*', 'metrics_test_zeroshot.json'))):
            with open(path) as f:
                m = json.load(f)
            per_class.append(pd.Series(m['per_class_f1']))
            confusion = confusion + np.asarray(m['confusion_matrix'])
        return pd.DataFrame(per_class).mean(), confusion


def mean_std(rows, metric):
    if rows is None:
        return '--'
    return f'{rows[metric].mean():.3f} $\\pm$ {rows[metric].std():.3f}'


def mean_of(rows, metric):
    return np.nan if rows is None else rows[metric].mean()


# ----------------------------------------------------------------------------- table writers

def write_table(df, name, caption, label, out_dir, notes='', wide=False, col_format=None):
    """Write df as a booktabs LaTeX table and a Markdown table. Cells may contain LaTeX."""
    env = 'table*' if wide else 'table'
    col_format = col_format or 'l' + 'c' * (df.shape[1] - 1)
    header = ' & '.join(df.columns) + ' \\\\'
    body = ' \\\\\n'.join(' & '.join(map(str, row)) for row in df.values) + ' \\\\'
    tex = (f'% Generated by scripts/make_paper_assets.py\n\\begin{{{env}}}[t]\n\\centering\n\\small\n'
           f'\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{tabular}}{{{col_format}}}\n\\toprule\n'
           f'{header}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n')
    if notes:
        tex += f'\\par\\smallskip\\footnotesize {notes}\n'
    tex += f'\\end{{{env}}}\n'
    with open(os.path.join(out_dir, f'{name}.tex'), 'w') as f:
        f.write(tex)

    def plain(s):
        s = str(s)
        for a, b in [('$\\pm$', '±'), ('$\\rightarrow$', '→'), ('\\textbf{', ''), ('\\textit{', ''),
                     ('\\quad ', '  '), ('\\%', '%'), ("\\'", "'"),
                     ('$\\Delta$', 'Δ'), ('$', ''), ('}', ''), ('{', '')]:
            s = s.replace(a, b)
        return s
    lines = [f'**{plain(caption)}**', '', '| ' + ' | '.join(map(plain, df.columns)) + ' |',
             '|' + '---|' * df.shape[1]]
    lines += ['| ' + ' | '.join(map(plain, row)) + ' |' for row in df.values]
    if notes:
        lines += ['', plain(notes)]
    with open(os.path.join(out_dir, f'{name}.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def bold_best(df, columns):
    """Bold the highest mean in each column (cells formatted as 'mean $\\pm$ std')."""
    for col in columns:
        values = df[col].map(lambda s: float(s.split()[0]) if s not in ('--', '') else -1)
        best = values.idxmax()
        df.loc[best, col] = f'\\textbf{{{df.loc[best, col]}}}'
    return df


# ----------------------------------------------------------------------------- tables

def table_dataset_splits(res, out):
    official = {}
    mapping = {}
    with open(os.path.join(res.save_dir, 'UcfCap', 'captions', 'youtube_mapping.txt')) as f:
        for line in f:
            if line.strip():
                clip, vid = line.split()
                mapping[vid] = clip
    for split in ['train', 'val', 'test']:
        with open(os.path.join(res.save_dir, 'UcfCap', 'captions', f'sents_{split}_lc_nopunc.txt')) as f:
            official[split] = {line.split(' ', 1)[0] for line in f if line.strip()}
    src = lambda vids: {re.sub(r'_x264_\d+$', '', mapping[v]) for v in vids}

    clips = res.clips
    rows = []
    for k in range(5):
        test = clips['fold'] == k
        val = clips[f'val_fold_{k}']
        train = ~test & ~val
        rows.append([f'Fold {k}', train.sum(), val.sum(), test.sum(),
                     clips.loc[test, 'source_video'].nunique()])
    df = pd.DataFrame(rows, columns=['', 'Train clips', 'Val clips', 'Test clips', 'Test source videos'])
    notes = (f'All {len(clips)} clips with frames on disk ({clips["source_video"].nunique()} source videos, '
             f'{clips["label"].nunique()} classes) are assigned to folds with StratifiedGroupKFold, grouping by '
             f'source video. For reference, the official UCF-CAP split has '
             f'{len(official["val"] & official["train"])}/{len(official["val"])} validation clips also in '
             f'the training file, and {len(src(official["test"]) & src(official["train"]))} of its '
             f'{len(src(official["test"]))} test source videos also contribute training clips.')
    write_table(df, 'dataset_splits', 'Leakage-free 5-fold cross-validation splits of UCF-CAP.',
                'tab:splits', out, notes=notes)


def table_main_results(res, out):
    rows = [
        ('Video only (CLIP ViT-L/14)', res.fusion(MAIN, 'human', 'video')),
        ('Zero-shot Qwen2.5-VL-7B', res.zero_shot()),
        ('Text only, generated captions', res.fusion(MAIN, 'generated', 'text')),
        ('Video + generated captions', res.fusion(MAIN, 'generated', 'add')),
        ('Text only, predefined captions', res.fusion(MAIN, 'human', 'text')),
        ('Video + predefined captions', res.fusion(MAIN, 'human', 'add')),
    ]
    df = pd.DataFrame([[name] + [mean_std(r, m) for m in METRICS] for name, r in rows],
                      columns=['Model'] + [METRIC_NAMES[m] for m in METRICS])
    deployable = df.iloc[:4].copy()
    df.iloc[:4] = bold_best(deployable, df.columns[1:]).values
    write_table(df, 'main_results',
                'Main results on UCF-CAP (12 classes, 5-fold grouped CV, mean $\\pm$ std over folds). '
                'Fusion uses additive fusion of frozen CLIP ViT-L/14 video features and DistilBERT caption '
                'embeddings. Bold: best among models that need no human annotation at test time.',
                'tab:main', out, wide=True)


def table_video_backbones(res, out):
    rows = []
    for run, name in BACKBONES.items():
        cells = [name]
        for cond, (setting, head) in CONDITIONS.items():
            r = res.fusion(run, setting, head)
            cells += [mean_std(r, 'accuracy'), mean_std(r, 'macro_f1')]
        rows.append(cells)
    columns = ['Video encoder'] + [f'{c} {m}' for c in CONDITIONS for m in ('Acc.', 'F1')]
    df = pd.DataFrame(rows, columns=columns)
    df = bold_best(df, columns[1:])
    df.columns = ['Video encoder'] + [f'{c} {m}' for c in ('No caption', '+ Gen.', '+ Pred.')
                                      for m in ('Acc.', 'Macro-F1')]
    write_table(df, 'video_backbones',
                'Effect of the video encoder under each caption condition (additive fusion with DistilBERT). '
                'Gen.: generated captions, Pred.: predefined captions.',
                'tab:backbones', out, wide=True)
    # Two-level header in the LaTeX version
    path = os.path.join(out, 'video_backbones.tex')
    tex = open(path).read()
    flat_header = ' & '.join(df.columns) + ' \\\\'
    two_level = ('Video encoder & \\multicolumn{2}{c}{No caption} & \\multicolumn{2}{c}{+ Generated} & '
                 '\\multicolumn{2}{c}{+ Predefined} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}'
                 '\\cmidrule(lr){6-7}\n & Acc. & Macro-F1 & Acc. & Macro-F1 & Acc. & Macro-F1 \\\\')
    open(path, 'w').write(tex.replace(flat_header, two_level, 1))


def table_caption_gain(res, out):
    """Gain from captions over video only, per video encoder, with paired-bootstrap CIs (scripts/significance.py)."""
    path = os.path.join(res.runs, 'significance_caption_gain.csv')
    if not os.path.exists(path):
        return
    sig = pd.read_csv(path).set_index('model_b')

    def gain(run, setting):
        r = sig.loc[f'{run}/{setting}/add']
        p = r['p_f1_holm']
        stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        return (f"{r['delta_macro_f1']:+.3f}{stars} [{r['f1_ci_low']:+.3f}, {r['f1_ci_high']:+.3f}]",
                r['folds_better'])

    rows = []
    for run, name in BACKBONES.items():
        g, fg = gain(run, 'generated')
        h, fh = gain(run, 'human')
        rows.append([name, f"{mean_of(res.fusion(run, 'human', 'video'), 'macro_f1'):.3f}", g, fg, h, fh])
    df = pd.DataFrame(rows, columns=['Video encoder', 'Video only', 'Gain, generated', 'Folds',
                                     'Gain, predefined', 'Folds '])
    write_table(df, 'caption_gain',
                'Macro-F1 gain from adding captions to each video encoder (additive fusion). Gains are computed on '
                'the pooled out-of-fold predictions, with 95\\% paired-bootstrap confidence intervals over source '
                'videos; Folds: number of the five folds in which the caption improves macro-F1. '
                'Holm-corrected over the eight comparisons: * $p<0.05$, ** $p<0.01$, *** $p<0.001$.',
                'tab:caption_gain', out, wide=True, col_format='lcrcrc')
    # LaTeX polish: superscript stars, true minus signs, two-level header
    path = os.path.join(out, 'caption_gain.tex')
    tex = open(path).read()
    for stars in ('***', '**', '*'):
        tex = re.sub(r'(\d)' + re.escape(stars) + ' ', r'\1$^{' + stars + '}$ ', tex)
    tex = re.sub(r'(?<=[\[ ])-(?=0\.)', '$-$', tex)
    tex = tex.replace('Video encoder & Video only & Gain, generated & Folds & Gain, predefined & Folds  \\\\',
                      'Video encoder & Video only & \\multicolumn{2}{c}{+ Generated} & \\multicolumn{2}{c}{+ Predefined} \\\\\n'
                      '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n'
                      ' & Macro-F1 & $\\Delta$ macro-F1 [95\\% CI] & Folds & $\\Delta$ macro-F1 [95\\% CI] & Folds \\\\')
    open(path, 'w').write(tex)


def table_fusion_strategies(res, out):
    rows = []
    for head, name in [('text', 'Text only'), ('concat', 'Concatenation'), ('add', 'Addition'), ('gated', 'Gated')]:
        cells = [name]
        for setting in ('generated', 'human'):
            r = res.fusion(MAIN, setting, head)
            cells += [mean_std(r, 'accuracy'), mean_std(r, 'macro_f1')]
            gate = mean_of(r, 'video_gate') if head == 'gated' else np.nan
            cells.append('--' if np.isnan(gate) else f'{gate:.2f}')
        rows.append(cells)
    df = pd.DataFrame(rows, columns=['Fusion', 'Gen. Acc.', 'Gen. Macro-F1', 'Gen. video weight',
                                     'Pred. Acc.', 'Pred. Macro-F1', 'Pred. video weight'])
    write_table(df, 'fusion_strategies',
                'Fusion strategies with CLIP ViT-L/14 video features, for generated (Gen.) and predefined '
                '(Pred.) captions. Video weight: mean gate value assigned to the video embedding by the '
                'gated head (0.5 = equal weighting).', 'tab:fusion', out, wide=True)


def table_caption_ablation(res, out):
    rows = [
        ('Predefined', 'Predefined', 'v1', 'human', 'fusion', MAIN),
        ('Qwen2.5-VL-7B, prompt v1', 'Predefined', 'v1', 'human_to_gen', 'fusion', MAIN),
        ('Qwen2.5-VL-7B, prompt v1', 'Generated', 'v1', 'generated', 'fusion', MAIN),
        ('Qwen2.5-VL-7B, prompt v2', 'Generated', 'v2', 'generated', 'fusion_captions_7Bv2', None),
        ('Qwen2.5-VL-32B, prompt v2', 'Generated', 'v2', 'generated', 'fusion_captions_32Bv2', None),
    ]
    table = []
    for test_caps, train_caps, _, setting, tsf_run, clip_run in rows:
        # Text-only does not depend on the video run; take it from the main run when it exists so the
        # same number is reported everywhere
        table.append([test_caps, train_caps,
                      mean_std(res.fusion(clip_run or tsf_run, setting, 'text'), 'macro_f1'),
                      mean_std(res.fusion(tsf_run, setting, 'add'), 'macro_f1'),
                      mean_std(res.fusion(clip_run, setting, 'add'), 'macro_f1') if clip_run else '--'])
    df = pd.DataFrame(table, columns=['Test captions', 'Text trained on', 'Text only',
                                      'TimeSformer + text', 'CLIP + text'])
    write_table(df, 'caption_ablation',
                'Caption source ablation (macro-F1). Prompt v1 asks for the main action; prompt v2 asks for '
                'unusual, suspicious, violent or dangerous activity. Neither names the classes.',
                'tab:captions', out, wide=True, col_format='llccc')


def table_text_encoders(res, out):
    rows = []
    for run, name in TEXT_ENCODERS.items():
        cells = [name]
        for setting, head in [('generated', 'text'), ('generated', 'add'), ('human', 'text'), ('human', 'add')]:
            cells.append(mean_std(res.fusion(run, setting, head), 'macro_f1'))
        rows.append(cells)
    df = pd.DataFrame(rows, columns=['Text encoder', 'Gen. text only', 'Gen. + CLIP video',
                                     'Pred. text only', 'Pred. + CLIP video'])
    df = bold_best(df, df.columns[1:]) if (df.iloc[:, 1:] != '--').all().all() else df
    write_table(df, 'text_encoders',
                'Text encoder ablation (macro-F1), each fine-tuned on the caption type it is tested on and '
                'fused additively with CLIP ViT-L/14 features. Gen.: generated, Pred.: predefined captions.',
                'tab:text_encoders', out, wide=True)


def prediction_quality(res, encoder):
    """Mean over folds of the caption-retrieval metrics of the predicted embeddings, or None."""
    paths = sorted(glob.glob(os.path.join(res.runs, f'caption_pred_{encoder}', 'fold*', 'prediction_quality.json')))
    if len(paths) != 5:
        return None
    return pd.DataFrame([json.load(open(p))['test'] for p in paths]).mean()


def table_caption_prediction(res, out):
    groups = [
        ('Baselines', [
            ('Video only', res.fusion(MAIN, 'human', 'video'), None),
            ('+ generated caption (Qwen2.5-VL-7B)', res.fusion(MAIN, 'generated', 'add'), None),
        ]),
        ('Predicted caption embedding (ours)', [
            ('+ predicted caption, CLIP text space', res.fusion('fusion_clip_predcap_clip', 'human', 'add'), 'clip'),
            ('+ predicted caption, MPNet space', res.fusion('fusion_clip_predcap_mpnet', 'human', 'add'), 'mpnet'),
        ]),
        ('Controls', [
            ('+ copy of the video features', res.fusion('fusion_clip_videocopy', 'human', 'add'), None),
            ('Video MLP, no side task', res.fusion('aux_caption_clip', 'video_aux', 'singletask'), None),
            ('Video MLP + caption-prediction side task', res.fusion('aux_caption_clip', 'video_aux', 'multitask'), None),
        ]),
        ('Upper bounds (human caption available)', [
            ('+ true caption, CLIP text space', res.fusion('fusion_clip_truecap_clip', 'human', 'add'), None),
            ('+ true caption, MPNet space', res.fusion('fusion_clip_truecap_mpnet', 'human', 'add'), None),
            ('+ predefined caption, fine-tuned DistilBERT', res.fusion(MAIN, 'human', 'add'), None),
        ]),
    ]
    rows = []
    for group, entries in groups:
        rows.append([f'\\textit{{{group}}}', '', '', ''])
        for name, r, encoder in entries:
            quality = prediction_quality(res, encoder) if encoder else None
            retrieval = '--' if quality is None else f'{quality["recall@5"]:.2f}'
            rows.append([f'\\quad {name}', mean_std(r, 'accuracy'), mean_std(r, 'macro_f1'), retrieval])
    df = pd.DataFrame(rows, columns=['Model (CLIP ViT-L/14 video features)', 'Acc.', 'Macro-F1',
                                     'Caption R@5'])
    write_table(df, 'caption_prediction',
                'Predicting the human-caption embedding from video. A predictor trained on the human captions '
                'of the training clips (cross-fitted) supplies a caption embedding at test time, when no '
                'caption exists. Caption R@5: fraction of test clips whose own human caption is among the five '
                'nearest test captions to the predicted embedding.',
                'tab:caption_prediction', out, wide=True, col_format='lccc')


def generation_quality(res, encoder):
    """Mean over folds of the diffusion generation-quality metrics, or None."""
    paths = sorted(glob.glob(os.path.join(res.runs, f'caption_diff_{encoder}', 'fold*', 'generation_quality.json')))
    if len(paths) != 5:
        return None
    rows = []
    for p in paths:
        q = json.load(open(p))
        rows.append({'sample_r5': q['sample']['recall@5'], 'mean_r5': q['sample_mean']['recall@5'],
                     'diversity': q['mean_pairwise_cosine_between_samples'],
                     **{f'probe_{k}': v for k, v in q['class_probe_macro_f1'].items()}})
    return pd.DataFrame(rows).mean()


def table_diffusion_caption(res, out):
    encoders = ('clip', 'mpnet')
    quality = {e: generation_quality(res, e) for e in encoders}
    regression = {e: prediction_quality(res, e) for e in encoders}
    fmt = lambda q, key: '--' if q is None or key not in q else f'{q[key]:.2f}'

    rows = [['\\textit{Generation quality (test clips)}', '', '']]
    rows.append(['\\quad Caption R@5, regression prediction'] + [fmt(regression[e], 'recall@5') for e in encoders])
    rows.append(['\\quad Caption R@5, one diffusion sample'] + [fmt(quality[e], 'sample_r5') for e in encoders])
    rows.append(['\\quad Caption R@5, mean of 10 diffusion samples'] + [fmt(quality[e], 'mean_r5') for e in encoders])
    rows.append(['\\quad Mean cosine between the 10 samples'] + [fmt(quality[e], 'diversity') for e in encoders])
    rows.append(['\\quad Class probe macro-F1, real captions'] + [fmt(quality[e], 'probe_real') for e in encoders])
    rows.append(['\\quad Class probe macro-F1, regression'] + [fmt(quality[e], 'probe_regression') for e in encoders])
    rows.append(['\\quad Class probe macro-F1, diffusion sample'] + [fmt(quality[e], 'probe_diffusion_sample')
                                                                    for e in encoders])

    f1 = lambda run, setting, head: mean_std(res.fusion(run, setting, head), 'macro_f1')
    rows.append(['\\textit{Classification macro-F1}', '', ''])
    video_only = mean_std(res.fusion(MAIN, 'human', 'video'), 'macro_f1')
    rows.append(['\\quad Video only', video_only, video_only])
    rows.append(['\\quad A: trained on real, tested with mean caption'] +
                [f1(f'realtrained_{e}', 'real_trained', 'mean_caption') for e in encoders])
    rows.append(['\\quad A: trained on real, tested with regression prediction'] +
                [f1(f'realtrained_{e}', 'real_trained', 'regression') for e in encoders])
    rows.append(['\\quad A: trained on real, tested with diffusion samples'] +
                [f1(f'realtrained_{e}', 'real_trained', 'diffusion') for e in encoders])
    rows.append(['\\quad A: trained on real, tested with mean of samples'] +
                [f1(f'realtrained_{e}', 'real_trained', 'diffusion_mean') for e in encoders])
    rows.append(['\\quad B: trained and tested on regression prediction'] +
                [f1(f'fusion_clip_predcap_{e}', 'human', 'add') for e in encoders])
    rows.append(['\\quad B: trained and tested on diffusion samples'] +
                [f1(f'fusion_clip_diffcap_{e}', 'human', 'add') for e in encoders])
    rows.append(['\\quad Upper bound: trained and tested on real captions'] +
                [f1(f'realtrained_{e}', 'real_trained', 'real') for e in encoders])
    df = pd.DataFrame(rows, columns=['', 'CLIP text space', 'MPNet space'])
    write_table(df, 'diffusion_caption',
                'Diffusion-generated caption embeddings (conditional DDPM with x0-prediction on CLIP video features, adapted from PhenoSeq). '
                'Protocol A: fusion head trained on real caption embeddings and tested with the given input '
                '(diffusion: class probabilities averaged over 10 samples). Protocol B: head trained and tested '
                'on generated embeddings (cross-fitted). Chance R@5 is about 0.014.',
                'tab:diffusion', out, wide=True, col_format='lcc')


def table_caption_masking(res, out):
    """Label-leakage check: captions with the crime-category words masked (scripts/mask_captions.py)."""
    path = os.path.join(res.runs, 'caption_masking', 'leakage.json')
    if not os.path.exists(path):
        return
    leak = {k: {r['class']: r for r in v} for k, v in json.load(open(path)).items()}
    pct = lambda src, key: f"{100 * leak[src]['All'][key]:.0f}\\%"
    CPU = 'fusion_clip_cpu'   # original captions, retrained on the same CPU setup as the masked runs
    f1 = lambda run, setting, head: mean_std(res.fusion(run, setting, head), 'macro_f1')
    rows = [['\\textit{Captions containing}', '', ''],
            ['\\quad any crime-category word', pct('human', 'any_verdict_word'), pct('generated', 'any_verdict_word')],
            ['\\quad a word naming their own class', pct('human', 'own_class_word'), pct('generated', 'own_class_word')],
            ['\\textit{Text only}', '', ''],
            ['\\quad original captions', f1(CPU, 'human', 'text'), f1(CPU, 'generated', 'text')],
            ['\\quad masked captions', f1('fusion_clip_masked_human', 'generated', 'text'),
             f1('fusion_clip_masked_generated', 'generated', 'text')],
            ['\\textit{CLIP video + caption}', '', ''],
            ['\\quad original captions', f1(CPU, 'human', 'add'), f1(CPU, 'generated', 'add')],
            ['\\quad masked captions', f1('fusion_clip_masked_human', 'generated', 'add'),
             f1('fusion_clip_masked_generated', 'generated', 'add')]]
    video_only = f1(MAIN, 'human', 'video')
    df = pd.DataFrame(rows, columns=['', 'Predefined (human)', 'Generated (Qwen2.5-VL-7B)'])
    write_table(df, 'caption_masking',
                'Label-leakage check. Words naming a crime category (class names, inflections and direct synonyms, '
                'e.g. robbing, arrested, explosion, thief) are replaced by [MASK] in training and test captions; '
                f'text encoder and fusion head are retrained. Macro-F1, mean $\\pm$ std over five folds; CLIP video '
                f'only: {video_only}.',
                'tab:masking', out, col_format='lcc')


def table_retrieved_captions(res, out):
    paths = sorted(glob.glob(os.path.join(res.runs, 'caption_pred_clip', 'fold*', 'retrieved_captions.csv')))
    if len(paths) != 5:
        return
    retrieved = pd.concat(map(pd.read_csv, paths))
    generated = pd.read_csv(os.path.join(res.save_dir, 'UcfCap', 'splits',
                                         'generated_captions_Qwen2.5-VL-7B-Instruct.csv'))
    df = retrieved.merge(generated, on='videoID')
    rng = np.random.default_rng(3)
    rows = []
    for c in res.classes:
        sub = df[df['label'] == c]
        r = sub.iloc[rng.integers(len(sub))]
        rows.append([c.replace('RoadAccidents', 'Road accidents'), r['predefined_caption'],
                     f'{r["retrieved_caption"]} ({r["retrieved_label"].replace("RoadAccidents", "Road acc.")})',
                     r['generated_caption']])
    table = pd.DataFrame(rows, columns=['Class', 'Human caption (not seen)',
                                        'Nearest training caption to the prediction', 'Qwen2.5-VL-7B caption'])
    write_table(table, 'retrieved_captions',
                'Captions for one random test clip per class: the clip\'s human caption (not available to the '
                'model), the training caption nearest to the predicted embedding (with its class), and the '
                'Qwen2.5-VL-7B caption.', 'tab:retrieved_captions', out, wide=True,
                col_format='lp{0.25\\textwidth}p{0.3\\textwidth}p{0.3\\textwidth}')


def per_class_models(res):
    return {
        'Zero-shot Qwen': res.zero_shot_details()[0],
        'Video (CLIP)': res.fusion_details(MAIN, 'human', 'video')[0],
        'Text (gen.)': res.fusion_details(MAIN, 'generated', 'text')[0],
        'Video + gen.': res.fusion_details(MAIN, 'generated', 'add')[0],
        'Text (pred.)': res.fusion_details(MAIN, 'human', 'text')[0],
        'Video + pred.': res.fusion_details(MAIN, 'human', 'add')[0],
    }


def table_per_class(res, out):
    """Per-class F1 of every model, plus class size and the most frequent confusion of each fusion model."""
    pretty = lambda c: c.replace('RoadAccidents', 'Road accidents')
    models = per_class_models(res)
    df = pd.DataFrame(models).loc[res.classes].round(2)
    df.loc['Macro average'] = df.mean().round(2)
    df = df.map(lambda v: f'{v:.2f}')

    def top_confusion(setting):
        cm = res.fusion_details(MAIN, setting, 'add')[1].astype(float)
        cm = cm / cm.sum(axis=1, keepdims=True)
        np.fill_diagonal(cm, 0)
        return [f'{pretty(res.classes[j])} ({cm[i, j]:.2f})' for i, j in enumerate(cm.argmax(1))]

    df['Confused with (gen.)'] = top_confusion('generated') + ['']
    df['Confused with (pred.)'] = top_confusion('human') + ['']
    counts = res.clips['label'].value_counts()
    df.insert(0, 'Clips', [str(counts[c]) for c in res.classes] + [str(len(res.clips))])
    df.index = [pretty(c) for c in df.index]
    df = df.reset_index().rename(columns={'index': 'Class'})
    write_table(df, 'per_class_f1',
                'Per-class results with CLIP ViT-L/14 video features. Columns 3--8: F1 (mean over the five folds). '
                'Last two columns: the class most often predicted instead of the true class by the fusion model with '
                'generated or predefined captions, with the fraction of the true class assigned to it '
                '(confusion matrices summed over folds).',
                'tab:per_class', out, wide=True, col_format='lrcccccccc')
    # Two-level header in the LaTeX version
    path = os.path.join(out, 'per_class_f1.tex')
    tex = open(path).read()
    flat = ' & '.join(df.columns) + ' \\\\'
    two = ('& & & & \\multicolumn{2}{c}{Generated captions} & \\multicolumn{2}{c}{Predefined captions} '
           '& \\multicolumn{2}{c}{Most confused with} \\\\\n'
           '\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n'
           'Class & Clips & Zero-shot & Video & Text & Video + text & Text & Video + text '
           '& Video + gen. & Video + pred. \\\\')
    assert flat in tex, flat
    open(path, 'w').write(tex.replace(flat, two, 1))


def table_caption_examples(res, out):
    generated = pd.read_csv(os.path.join(res.save_dir, 'UcfCap', 'splits',
                                         'generated_captions_Qwen2.5-VL-7B-Instruct.csv'))
    df = res.clips.merge(generated, on='videoID')
    rng = np.random.default_rng(3)
    rows = []
    for c in res.classes:
        sub = df[df['label'] == c]
        r = sub.iloc[rng.integers(len(sub))]
        rows.append([c.replace('RoadAccidents', 'Road accidents'), r['caption'], r['generated_caption']])
    table = pd.DataFrame(rows, columns=['Class', 'Predefined caption (UCF-CAP)', 'Generated caption (Qwen2.5-VL-7B)'])
    write_table(table, 'caption_examples',
                'Predefined and generated captions for one randomly drawn clip per class.',
                'tab:caption_examples', out, wide=True, col_format='lp{0.38\\textwidth}p{0.42\\textwidth}')


# ----------------------------------------------------------------------------- figures

def style():
    plt.rcParams.update({
        'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'font.family': 'DejaVu Sans',
        'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'xtick.color': INK_2, 'ytick.color': INK_2,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True,
        'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False, 'savefig.bbox': 'tight',
        'pdf.fonttype': 42,
    })


def save(fig, name, out):
    fig.savefig(os.path.join(out, f'{name}.pdf'))
    fig.savefig(os.path.join(out, f'{name}.png'), dpi=300)
    plt.close(fig)


def fig_headline(res, out):
    # Muted palette matching the reference figure supplied by the author (tan / steel blue / navy)
    palette = {'No caption': '#d6bea6', 'Generated': '#7db4ca', 'Predefined': '#2c6584'}
    fig, ax = plt.subplots(figsize=(6.8, 1.6))
    names = list(BACKBONES.values())
    x = np.arange(len(names))
    width = 0.26
    for i, (cond, (setting, head)) in enumerate(CONDITIONS.items()):
        rows = [res.fusion(run, setting, head) for run in BACKBONES]
        means = [mean_of(r, 'macro_f1') for r in rows]
        stds = [np.nan if r is None else r['macro_f1'].std() for r in rows]
        pos = x + (i - 1) * width
        ax.bar(pos, means, width - 0.03, color=palette[cond], label=cond, edgecolor='white', linewidth=0.6)
        ax.errorbar(pos, means, yerr=stds, fmt='none', ecolor=INK_2, elinewidth=0.7, capsize=1.5)
        for p_, m, s_ in zip(pos, means, stds):
            ax.text(p_, m + s_ + 0.01, f'{m:.2f}', ha='center', va='bottom', fontsize=6, color=INK)
    zs = mean_of(res.zero_shot(), 'macro_f1')
    ax.axhline(zs, color=INK_2, linestyle='--', linewidth=0.8, label=f'Zero-shot Qwen2.5-VL ({zs:.2f})')
    ax.set_xticks(x, names, fontsize=6.5)
    ax.set_ylabel('Macro-F1', fontsize=6.5)
    ax.tick_params(axis='y', labelsize=6.5)
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
    ax.grid(axis='x', visible=False)
    ax.tick_params(axis='x', length=0)
    ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=7)
    save(fig, 'fig_headline', out)


def fig_overview(res, out):
    """Compact multi-panel summary: unimodal models, video encoders, text encoders, fusion strategies.
    Top row macro-F1 (solid), bottom row ROC-AUC (hatched); colour = caption condition."""
    ZS = '#b9b7b0'
    mean = lambda rows, m: np.nan if rows is None else rows[m].mean()
    clip_video = res.fusion(MAIN, 'human', 'video')
    gen, pred = ('generated', 'add'), ('human', 'add')
    panels = [
        ('Single modality', [('', [(None, res.zero_shot(), ZS),
                                   (None, clip_video, COLORS['No caption']),
                                   (None, res.fusion(MAIN, 'generated', 'text'), COLORS['Generated']),
                                   (None, res.fusion(MAIN, 'human', 'text'), COLORS['Predefined'])])]),
        ('Video encoders', [(name.split(' (')[0].replace('CLIP ViT-L/14', 'CLIP'),
                             [(None, res.fusion(run, s_, h), COLORS[c]) for c, (s_, h) in CONDITIONS.items()])
                            for run, name in BACKBONES.items()]),
        ('Text encoders', [(name.split(' (')[0].split('-')[0].replace('MPNet', 'MPNet'),
                                         [(None, res.fusion(run, *gen), COLORS['Generated']),
                                          (None, res.fusion(run, *pred), COLORS['Predefined'])])
                                        for run, name in TEXT_ENCODERS.items()]),
        ('Fusion strategies', [(name, [(None, res.fusion(MAIN, 'generated', head), COLORS['Generated']),
                                             (None, res.fusion(MAIN, 'human', head), COLORS['Predefined'])])
                                     for head, name in [('concat', 'Concat'), ('add', 'Add'), ('gated', 'Gated')]]),
    ]
    widths = [sum(len(bars) for _, bars in groups) + 1.3 * (len(groups) - 1) for _, groups in panels]
    fig, axes = plt.subplots(2, len(panels), figsize=(7.2, 2.9), sharey='row',
                             gridspec_kw={'width_ratios': widths, 'wspace': 0.14, 'hspace': 0.12})
    rows = [('macro_f1', 'Macro-F1', (0.25, 0.70), None), ('roc_auc', 'ROC-AUC', (0.70, 0.95), '////')]
    for r, (metric, label, ylim, hatch) in enumerate(rows):
        for c, (title, groups) in enumerate(panels):
            ax = axes[r, c]
            x, ticks, ticklabels = 0.0, [], []
            for gname, bars in groups:
                start = x
                for bname, rows_, colour in bars:
                    ax.bar(x, mean(rows_, metric), 0.86, color=colour, hatch=hatch, edgecolor='white',
                           linewidth=0)
                    if bname:
                        ticks.append(x); ticklabels.append(bname)
                    x += 1
                if gname:
                    ticks.append((start + x - 1) / 2); ticklabels.append(gname)
                x += 1.3
            if c > 0:   # reference: CLIP video only
                ax.axhline(mean(clip_video, metric), color=INK_2, linestyle=':', linewidth=0.8)
            ax.set_ylim(*ylim)
            ax.set_xlim(-0.7, x - 1.6)
            ax.grid(axis='x', visible=False)
            ax.tick_params(axis='x', length=0)
            ax.set_xticks(ticks, ticklabels if r == 1 else [''] * len(ticks), fontsize=6.0)
            if r == 0:
                ax.set_title(title, fontsize=7.5)
            if c == 0:
                ax.set_ylabel(label)
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            else:
                ax.tick_params(axis='y', length=0)
    handles = [matplotlib.patches.Patch(color=ZS, label='Zero-shot Qwen2.5-VL'),
               matplotlib.patches.Patch(color=COLORS['No caption'], label='No caption (video only)'),
               matplotlib.patches.Patch(color=COLORS['Generated'], label='Generated captions'),
               matplotlib.patches.Patch(color=COLORS['Predefined'], label='Predefined captions'),
               matplotlib.lines.Line2D([], [], color=INK_2, linestyle=':', label='CLIP video only')]
    fig.legend(handles=handles, ncol=5, loc='lower center', bbox_to_anchor=(0.5, -0.1), fontsize=6.8,
               handlelength=1.4, columnspacing=1.2)
    save(fig, 'fig_overview', out)


def fig_caption_gain(res, out):
    """Dot plot: pooled macro-F1 gain over video only per encoder, 95% bootstrap CI (significance_caption_gain)."""
    base = {run: res.fusion(run, 'human', 'video') for run in BACKBONES}
    runs = sorted((r for r in BACKBONES if base[r] is not None), key=lambda r: base[r]['macro_f1'].mean())
    sig = pd.read_csv(os.path.join(res.runs, 'significance_caption_gain.csv')).set_index('model_b')
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for offset, cond in [(0.14, 'Generated'), (-0.14, 'Predefined')]:
        setting, head = CONDITIONS[cond]
        for i, run in enumerate(runs):
            r = sig.loc[f'{run}/{setting}/{head}']
            d, lo, hi = r['delta_macro_f1'], r['f1_ci_low'], r['f1_ci_high']
            ax.errorbar(d, i + offset, xerr=[[d - lo], [hi - d]], fmt='o', color=COLORS[cond], markersize=4,
                        markeredgecolor='white', markeredgewidth=0.8, elinewidth=0.9, capsize=0,
                        label=f'+ {cond.lower()}' if i == 0 else None)
            ax.text(hi + 0.008, i + offset, f'{d:+.2f}', ha='left', va='center', fontsize=6, color=INK_2)
    ax.set_yticks(np.arange(len(runs)), [f'{BACKBONES[r].split(" (")[0]} ({base[r]["macro_f1"].mean():.2f})'
                                         for r in runs])
    ax.axvline(0, color=INK_2, linewidth=0.7)
    ax.set_xlim(-0.04, 0.36)
    ax.set_xlabel('Macro-F1 gain over video only')
    ax.set_ylim(-0.5, len(runs) - 0.5)
    ax.grid(axis='y', visible=False)
    ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.45, 0.98), handletextpad=0.2, columnspacing=1.2)
    save(fig, 'fig_caption_gain_vs_video', out)


def fig_encoder_ablation(res, out):
    """Three panels on one macro-F1 axis: (a) video encoders under the three caption conditions,
    (b) text encoders and (c) fusion strategies with generated / human captions and CLIP video features,
    CLIP video only as a dashed line in (b) and (c). Mean ± std over folds. Same muted palette as
    fig_headline; marker shape is a second encoding."""
    palette = {'No caption': '#d6bea6', 'Generated': '#7db4ca', 'Predefined': '#2c6584'}
    marker = {'No caption': 's', 'Generated': 'o', 'Predefined': 'D'}
    label = {'No caption': 'Video only', 'Generated': '+ Generated', 'Predefined': '+ Human'}
    three = {'No caption': -0.25, 'Generated': 0.0, 'Predefined': 0.25}
    two = {'Generated': -0.16, 'Predefined': 0.16}
    gen, hum = 'Generated', 'Predefined'
    # each row: (tick label, {condition: (run, setting, head)})
    video_rows = [(name, {c: (run, *CONDITIONS[c]) for c in CONDITIONS}) for run, name in
                  [('fusion', 'TimeSformer'), ('fusion_videomae', 'VideoMAE'), ('fusion_siglip', 'SigLIP'),
                   ('fusion_clip_l14', 'CLIP ViT-L/14')]]
    text_rows = [(name, {c: (run, *CONDITIONS[c]) for c in (gen, hum)}) for run, name in
                 [('fusion_clip_l14', 'DistilBERT'), ('fusion_clip_roberta-base', 'RoBERTa'),
                  ('fusion_clip_deberta-v3-base', 'DeBERTa-v3'), ('fusion_clip_all-mpnet-base-v2', 'MPNet')]]
    fusion_rows = [(name, {gen: (MAIN, 'generated', head), hum: (MAIN, 'human', head)}) for head, name in
                   [('text', 'Text only'), ('concat', 'Concat.'), ('add', 'Addition'), ('gated', 'Gated')]]
    panels = [(video_rows, '(a) Video encoder'), (text_rows, '(b) Text encoder'), (fusion_rows, '(c) Fusion')]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.5), sharex=True, gridspec_kw={'wspace': 0.42})
    clip_video = res.fusion(MAIN, 'human', 'video')['macro_f1'].mean()
    for p, (ax, (rows, title)) in enumerate(zip(axes, panels)):
        for i, (_, spec) in enumerate(rows):
            offsets = three if len(spec) == 3 else two
            for cond, key in spec.items():
                r = res.fusion(*key)
                if r is None:
                    continue
                ax.errorbar(r['macro_f1'].mean(), i + offsets[cond], xerr=r['macro_f1'].std(), fmt=marker[cond],
                            color=palette[cond], markersize=3.6, markeredgecolor=INK_2, markeredgewidth=0.5,
                            elinewidth=0.9, capsize=0, ecolor=palette[cond],
                            label=label[cond] if (p == 0 and i == 0) else None, zorder=3)
        if p > 0:
            ax.axvline(clip_video, color='#8a8984', linestyle=(0, (3, 2)), linewidth=0.55, zorder=1)
        ax.set_yticks(np.arange(len(rows)), [name for name, _ in rows], fontsize=7)
        ax.set_ylim(len(rows) - 0.6, -0.6)
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
        ax.set_title(title, loc='left', fontsize=8, color=INK)
        ax.set_xlabel('Macro-F1')
    axes[0].set_xlim(0.2, 0.75)
    axes[0].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(matplotlib.lines.Line2D([], [], color='#8a8984', linestyle=(0, (3, 2)), linewidth=0.55))
    labels.append(f'CLIP video only ({clip_video:.2f})')
    fig.legend(handles, labels, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 0.98), fontsize=7,
               handletextpad=0.3, columnspacing=1.4)
    save(fig, 'fig_encoder_ablation', out)


def fig_frame_sampling(res, out, clip='Shooting046_x264_0012', fps=30):
    """Timeline (Gantt-style) of the frames each model sees in one clip: x = time (s) / frame index,
    one row per sampling scheme, alternating bands = TSN segments, ticks = sampled frames.
    Thumbnails of the clip along the top. Uses the same segment_indices as the pipeline."""
    from PIL import Image
    from data_loader.ucf_cap_cv import segment_indices
    frames_dir = os.path.join(res.save_dir, 'UcfCap', 'YouTubeClips', clip)
    paths = sorted(glob.glob(os.path.join(frames_dir, '*.jpg')))
    n = len(paths)
    rng_state = np.random.get_state()
    np.random.seed(0)  # one illustrative draw of the training-time random offsets
    random32 = segment_indices(n, 32, random_offset=True)
    np.random.set_state(rng_state)
    # (label, model note, segments, sampled frame indices)
    rows = [
        ('All frames', 'CLIP: all frames, + motion', None, np.arange(n)),
        ('32 segments, centre', 'CLIP, SigLIP (main)', 32, segment_indices(n, 32, False)),
        ('32 segments, random', 'temporal transformer (training)', 32, random32),
        ('16 segments, 3 offsets', 'VideoMAE (test)', 16,
         np.concatenate([segment_indices(n, 16, False, offset=o) for o in (1 / 6, 1 / 2, 5 / 6)])),
        ('16 segments, centre', 'TimeSformer (test), Qwen2.5-VL', 16, segment_indices(n, 16, False)),
    ]
    accent, band = '#2c6584', ('#f3f1ec', '#e6e3dc')

    fig = plt.figure(figsize=(7.0, 2.7))
    thumbs = fig.add_axes([0.17, 0.74, 0.76, 0.20])
    ax = fig.add_axes([0.17, 0.22, 0.76, 0.50], sharex=thumbs)
    t = lambda i: i / fps
    duration = n / fps
    # Thumbnail strip: 8 frames at equal times, each drawn over its own time span
    k = 8
    width = duration / k
    for j in range(k):
        i = int((j + 0.5) * n / k)
        img = np.asarray(Image.open(paths[i]).convert('RGB'))
        thumbs.imshow(img, extent=(j * width + 0.04, (j + 1) * width - 0.04, 0, 1), aspect='auto')
    thumbs.set_xlim(0, duration)
    thumbs.set_ylim(0, 1)
    thumbs.axis('off')

    for r, (label, note, segments, idx) in enumerate(rows):
        if segments:
            edges = np.linspace(0, n, segments + 1)
            for s in range(segments):
                ax.add_patch(matplotlib.patches.Rectangle((t(edges[s]), r - 0.36), t(edges[s + 1] - edges[s]), 0.72,
                                                          color=band[s % 2], linewidth=0, zorder=1))
        else:
            ax.add_patch(matplotlib.patches.Rectangle((0, r - 0.36), duration, 0.72, color=band[0], linewidth=0,
                                                      zorder=1))
        lw = 0.25 if segments is None else 0.9
        ax.vlines(t(idx + 0.5), r - 0.30, r + 0.30, color=accent, linewidth=lw, zorder=2)
        ax.text(duration + 0.15, r, f'{len(idx)}', va='center', ha='left', fontsize=6.5, color=INK_2)
        ax.text(-0.15, r, label, va='center', ha='right', fontsize=7, color=INK)
    ax.text(duration + 0.15, -0.75, 'frames', va='center', ha='left', fontsize=6.5, color=INK_2)
    ax.set_ylim(len(rows) - 0.5, -0.55)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.grid(False)
    ax.set_xlim(0, duration)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax.tick_params(axis='x', labelsize=6.5, pad=1.5)
    ax.text(-0.15, len(rows) - 0.5, 'Time (s)', transform=ax.transData, ha='right', va='top', fontsize=6.5,
            color=INK_2, clip_on=False)
    frame_axis = ax.secondary_xaxis('bottom', functions=(lambda s: s * fps, lambda f: f / fps))
    frame_axis.spines['bottom'].set_position(('outward', 16))
    frame_axis.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(30))
    frame_axis.tick_params(labelsize=6.5, colors=INK_2, pad=1.5)
    frame_axis.set_xlabel(f'Frame index ({fps} fps)', fontsize=6.5, color=INK_2, labelpad=2)
    save(fig, 'fig_frame_sampling', out)


def fig_per_class(res, out):
    models = per_class_models(res)
    df = pd.DataFrame(models).loc[res.classes]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(df.values, cmap=SEQ_CMAP, vmin=0, vmax=0.9, aspect='auto')
    ax.set_xticks(range(df.shape[1]), df.columns, rotation=30, ha='right')
    ax.set_yticks(range(df.shape[0]), [c.replace('RoadAccidents', 'Road accidents') for c in df.index])
    ax.grid(False)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6.5, color='white' if v > 0.5 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label='F1')
    save(fig, 'fig_per_class', out)


def fig_confusion(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), constrained_layout=True)
    names = [c.replace('RoadAccidents', 'RoadAcc.') for c in res.classes]
    for ax, (title, setting) in zip(axes, [('Video + generated captions', 'generated'),
                                            ('Video + predefined captions', 'human')]):
        cm = res.fusion_details(MAIN, setting, 'add')[1]
        cm = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xticks(range(len(names)), names, rotation=90)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel('Predicted')
        ax.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                if cm[i, j] >= 0.15:
                    ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=5.5,
                            color='white' if cm[i, j] > 0.5 else INK)
    axes[0].set_ylabel('True')
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label='Fraction of true class')
    save(fig, 'fig_confusion', out)


def fig_class_distribution(res, out):
    counts = res.clips.groupby('label').agg(clips=('videoID', 'size'), videos=('source_video', 'nunique'))
    counts.index = [c.replace('RoadAccidents', 'Road accidents') for c in counts.index]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    y = np.arange(len(counts))
    ax.barh(y, counts['clips'], color=SINGLE, height=0.7)
    for i, (n, v) in enumerate(zip(counts['clips'], counts['videos'])):
        ax.text(n + 3, i, f'{n} clips / {v} videos', va='center', fontsize=6.5, color=INK_2)
    ax.set_yticks(y, counts.index)
    ax.invert_yaxis()
    ax.set_xlabel('Clips')
    ax.set_xlim(0, counts['clips'].max() * 1.6)
    ax.grid(axis='y', visible=False)
    save(fig, 'fig_class_distribution', out)


def fig_caption_length(res, out):
    generated = pd.read_csv(os.path.join(res.save_dir, 'UcfCap', 'splits',
                                         'generated_captions_Qwen2.5-VL-7B-Instruct.csv'))
    lengths = {'Predefined': res.clips['caption'].str.split().str.len(),
               'Generated': generated['generated_caption'].str.split().str.len()}
    bins = np.arange(1, 26)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    width = 0.42
    for i, (name, l) in enumerate(lengths.items()):
        freq = l.value_counts(normalize=True).reindex(bins, fill_value=0)
        ax.bar(bins + (i - 0.5) * width, freq.values, width - 0.04, color=COLORS[name],
               label=f'{name} (median {int(l.median())} words)')
    ax.set_xlabel('Caption length (words)')
    ax.set_ylabel('Fraction of clips')
    ax.grid(axis='x', visible=False)
    ax.legend(ncol=1, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    save(fig, 'fig_caption_length', out)


def fig_overfitting(res, out):
    histories = []
    for path in sorted(glob.glob(os.path.join(res.runs, 'video_timesformer', 'fold*', 'history.json'))):
        with open(path) as f:
            histories.append(pd.DataFrame(json.load(f)))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
    for ax, col, label in [(axes[0], 'train_loss', 'Training loss'), (axes[1], 'val_macro_f1', 'Validation macro-F1')]:
        for h in histories:
            ax.plot(h['epoch'], h[col], color=GRID, linewidth=1.2)
        ax.plot([], [], color=GRID, linewidth=1.2, label='Individual folds')
        mean = pd.concat([h.set_index('epoch')[col] for h in histories], axis=1).mean(axis=1)
        ax.plot(mean.index, mean.values, color=SINGLE, linewidth=2, label='Mean over folds')
        ax.set_xlabel('Epoch')
        ax.set_title(label, loc='left')
    clip_f1 = mean_of(res.fusion(MAIN, 'human', 'video'), 'macro_f1')
    axes[1].axhline(clip_f1, color=INK_2, linestyle='--', linewidth=0.9)
    axes[1].text(1, clip_f1 + 0.01, f'Frozen CLIP features ({clip_f1:.2f})', fontsize=6.5, color=INK_2)
    axes[1].set_ylim(0, 0.5)
    axes[0].legend(loc='upper right')
    fig.tight_layout()
    save(fig, 'fig_overfitting', out)


def main(args):
    tables, figures = os.path.join(args.out_dir, 'tables'), os.path.join(args.out_dir, 'figures')
    os.makedirs(tables, exist_ok=True)
    os.makedirs(figures, exist_ok=True)
    res = Results(args.save_dir)
    style()
    for build in (table_dataset_splits, table_main_results, table_video_backbones, table_fusion_strategies,
                  table_caption_ablation, table_text_encoders, table_per_class, table_caption_examples,
                  table_caption_prediction, table_retrieved_captions, table_diffusion_caption,
                  table_caption_masking, table_caption_gain):
        build(res, tables)
        print(f'table  {build.__name__[6:]}')
    for build in (fig_headline, fig_overview, fig_caption_gain, fig_per_class, fig_confusion, fig_class_distribution,
                  fig_caption_length, fig_overfitting, fig_encoder_ablation, fig_frame_sampling):
        build(res, figures)
        print(f'figure {build.__name__}')


if __name__ == '__main__':
    root = os.path.join(os.path.dirname(__file__), '..')
    parser = argparse.ArgumentParser(description='Generate paper tables and figures')
    parser.add_argument('--save_dir', default=os.path.join(root, 'data'))
    parser.add_argument('--out_dir', default=os.path.join(root, 'paper'))
    main(parser.parse_args())
