"""
Paired significance tests for the key comparisons of the paper.

Every clip is in exactly one CV test fold, so the per-clip test predictions of a
model, pooled over the 5 folds, cover all 1,827 clips once. For each comparison
(B vs A) this computes on those pooled predictions:
  * delta macro F1 and delta accuracy (B - A),
  * 95% CI and two-sided p-value from a paired bootstrap that resamples whole
    source videos (clips of one UCF-Crime video are not independent),
  * exact McNemar test on per-clip correctness,
  * number of folds in which B beats A on macro F1,
then applies a Holm correction to the bootstrap p-values of macro F1.

Inputs: data/runs/<run>/fold*/preds_<setting>_<head>.csv (src/fusion/train_fusion.py)
        data/runs/zeroshot_qwen2.5vl_7b/predictions.csv (scripts/zero_shot_vlm.py)
Output: data/runs/<family>.csv and paper/tables/<family>.{tex,md}, for the families
        'significance' (main comparisons) and 'significance_caption_prediction'
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ZERO_SHOT = ('zeroshot_qwen2.5vl_7b', None, None)

# (label, A, B): delta is B - A. A model is (run, setting, head).
COMPARISONS = [
    ('CLIP video $\\rightarrow$ + generated captions',
     ('fusion_clip_l14', 'human', 'video'), ('fusion_clip_l14', 'generated', 'add')),
    ('CLIP video $\\rightarrow$ + predefined captions',
     ('fusion_clip_l14', 'human', 'video'), ('fusion_clip_l14', 'human', 'add')),
    ('CLIP + generated $\\rightarrow$ + predefined captions',
     ('fusion_clip_l14', 'generated', 'add'), ('fusion_clip_l14', 'human', 'add')),
    ('Zero-shot Qwen2.5-VL $\\rightarrow$ CLIP + generated',
     ZERO_SHOT, ('fusion_clip_l14', 'generated', 'add')),
    ('Text only (generated) $\\rightarrow$ CLIP + generated',
     ('fusion_clip_l14', 'generated', 'text'), ('fusion_clip_l14', 'generated', 'add')),
    ('Text only (predefined) $\\rightarrow$ CLIP + predefined',
     ('fusion_clip_l14', 'human', 'text'), ('fusion_clip_l14', 'human', 'add')),
    ('TimeSformer video $\\rightarrow$ + generated captions',
     ('fusion', 'human', 'video'), ('fusion', 'generated', 'add')),
    ('TimeSformer video $\\rightarrow$ CLIP video',
     ('fusion', 'human', 'video'), ('fusion_clip_l14', 'human', 'video')),
    ('Caption prompt v1 $\\rightarrow$ v2 (TimeSformer + generated)',
     ('fusion', 'generated', 'add'), ('fusion_captions_7Bv2', 'generated', 'add')),
    ('Text trained on predefined $\\rightarrow$ on generated (CLIP, tested on generated)',
     ('fusion_clip_l14', 'human_to_gen', 'add'), ('fusion_clip_l14', 'generated', 'add')),
]

# Cross-modal caption prediction (src/crossmodal/predict_caption_embedding.py): a separate family,
# Holm-corrected on its own so the main comparisons are unaffected
PREDCAP = ('fusion_clip_predcap_clip', 'human', 'add')
COMPARISONS_CAPTION_PREDICTION = [
    ('CLIP video $\\rightarrow$ + predicted caption embedding',
     ('fusion_clip_l14', 'human', 'video'), PREDCAP),
    ('CLIP + generated caption $\\rightarrow$ + predicted caption embedding',
     ('fusion_clip_l14', 'generated', 'add'), PREDCAP),
    ('Capacity control (video copy) $\\rightarrow$ + predicted caption embedding',
     ('fusion_clip_videocopy', 'human', 'add'), PREDCAP),
    ('Video classifier $\\rightarrow$ + caption-prediction side task',
     ('aux_caption_clip', 'video_aux', 'singletask'), ('aux_caption_clip', 'video_aux', 'multitask')),
    ('Caption side task $\\rightarrow$ predicted caption as input',
     ('aux_caption_clip', 'video_aux', 'multitask'), PREDCAP),
    ('Predicted $\\rightarrow$ true caption embedding (same frozen CLIP text space)',
     PREDCAP, ('fusion_clip_truecap_clip', 'human', 'add')),
]

# Diffusion-generated caption embeddings (src/crossmodal/diffusion_caption.py), CLIP text space.
# Protocol A: head trained on real captions, tested with other inputs; protocol B: trained and tested
# on generated (cross-fitted) embeddings
REAL_TRAINED = lambda name, enc='clip': (f'realtrained_{enc}', 'real_trained', name)


def _diffusion_family(enc, tag):
    rt = lambda name: REAL_TRAINED(name, enc)
    return [
        (f'[{tag}] CLIP video $\\rightarrow$ A: diffusion caption', ('fusion_clip_l14', 'human', 'video'),
         rt('diffusion')),
        (f'[{tag}] A: mean caption $\\rightarrow$ A: diffusion caption', rt('mean_caption'), rt('diffusion')),
        (f'[{tag}] A: regression $\\rightarrow$ A: diffusion caption', rt('regression'), rt('diffusion')),
        (f'[{tag}] B: regression $\\rightarrow$ B: diffusion caption', (f'fusion_clip_predcap_{enc}', 'human', 'add'),
         (f'fusion_clip_diffcap_{enc}', 'human', 'add')),
        (f'[{tag}] A: diffusion $\\rightarrow$ A: real caption', rt('diffusion'), rt('real')),
    ]


# Caption gain per video encoder (table caption_gain): Holm-corrected over the eight comparisons
ENCODER_RUNS = [('TimeSformer', 'fusion'), ('VideoMAE', 'fusion_videomae'), ('SigLIP', 'fusion_siglip'),
                ('CLIP ViT-L/14', 'fusion_clip_l14')]
COMPARISONS_CAPTION_GAIN = [
    (f'{name}: video $\\rightarrow$ + {cap} captions', (run, 'human', 'video'), (run, setting, 'add'))
    for name, run in ENCODER_RUNS for cap, setting in (('generated', 'generated'), ('predefined', 'human'))
]

# Label-leakage check (scripts/mask_captions.py): masked captions are the 'generated' setting of these runs
MASKED_HUMAN = ('fusion_clip_masked_human', 'generated', 'add')
MASKED_GEN = ('fusion_clip_masked_generated', 'generated', 'add')
CPU = 'fusion_clip_cpu'      # original captions, text encoder retrained on the same CPU setup as the masked runs
CPU = 'fusion_clip_cpu'   # original captions retrained on the same CPU setup as the masked runs
COMPARISONS_MASKING = [
    ('CLIP + predefined $\\rightarrow$ + masked predefined', (CPU, 'human', 'add'), MASKED_HUMAN),
    ('CLIP video $\\rightarrow$ + masked predefined', ('fusion_clip_l14', 'human', 'video'), MASKED_HUMAN),
    ('CLIP + generated $\\rightarrow$ + masked predefined', (CPU, 'generated', 'add'), MASKED_HUMAN),
    ('Text only: predefined $\\rightarrow$ masked predefined', (CPU, 'human', 'text'),
     ('fusion_clip_masked_human', 'generated', 'text')),
    ('CLIP + generated $\\rightarrow$ + masked generated', (CPU, 'generated', 'add'), MASKED_GEN),
]

# Temporal variants of the CLIP video embedding (scripts/build_temporal_variants.py,
# src/unimodal/train_temporal.py) vs the 32-frame mean+max baseline: 3 variants x 3 conditions
TEMPORAL_VARIANTS = [('all frames', 'fusion_clip_all'), ('all frames + motion', 'fusion_clip_all_motion'),
                     ('temporal transformer', 'fusion_clip_temporal')]
COMPARISONS_TEMPORAL = [
    (f'{cond}: CLIP 32 frames $\\rightarrow$ {name}', ('fusion_clip_l14', setting, head), (run, setting, head))
    for name, run in TEMPORAL_VARIANTS
    for cond, (setting, head) in (('video only', ('human', 'video')), ('+ generated', ('generated', 'add')),
                                  ('+ predefined', ('human', 'add')))
]

# Full frame squashed to 224x224 vs the default resize + centre crop (which drops ~25% of the width)
COMPARISONS_FULL_FRAME = [
    (f'{cond}: CLIP centre crop $\\rightarrow$ full frame', ('fusion_clip_l14', setting, head),
     ('fusion_clip_full', setting, head))
    for cond, (setting, head) in (('video only', ('human', 'video')), ('+ generated', ('generated', 'add')),
                                  ('+ predefined', ('human', 'add')))
]

# In-context fusion: Qwen2.5-VL-7B given the caption in its prompt (scripts/zero_shot_vlm.py --conditions)
VLM = lambda inp, cap: (f'zeroshot_qwen7b_{inp}_{cap}', None, None)
COMPARISONS_VLM = [
    ('VLM video $\\rightarrow$ VLM video + generated', VLM('video', 'none'), VLM('video', 'generated')),
    ('VLM video $\\rightarrow$ VLM video + predefined', VLM('video', 'none'), VLM('video', 'human')),
    ('VLM video + generated $\\rightarrow$ VLM video + predefined', VLM('video', 'generated'), VLM('video', 'human')),
    ('VLM video + predefined $\\rightarrow$ VLM video + masked predefined', VLM('video', 'human'), VLM('video', 'masked_human')),
    ('VLM predefined caption only $\\rightarrow$ VLM video + predefined', VLM('text', 'human'), VLM('video', 'human')),
    ('VLM generated caption only $\\rightarrow$ VLM video + generated', VLM('text', 'generated'),
     VLM('video', 'generated')),
    ('VLM video + generated $\\rightarrow$ trained fusion CLIP + generated', VLM('video', 'generated'),
     ('fusion_clip_l14', 'generated', 'add')),
    ('VLM video + predefined $\\rightarrow$ trained fusion CLIP + predefined', VLM('video', 'human'),
     ('fusion_clip_l14', 'human', 'add')),
]

# Appendix: every CLIP video variant vs the 32-frame centre-crop baseline in one Holm family (4 x 3)
COMPARISONS_VIDEO_VARIANTS = COMPARISONS_TEMPORAL + [
    (f'{cond}: CLIP 32 frames $\\rightarrow$ full frame', ('fusion_clip_l14', setting, head),
     ('fusion_clip_full', setting, head))
    for cond, (setting, head) in (('video only', ('human', 'video')), ('+ generated', ('generated', 'add')),
                                  ('+ predefined', ('human', 'add')))
]

# Holm correction runs over both caption spaces (ten comparisons)
COMPARISONS_DIFFUSION = _diffusion_family('clip', 'CLIP') + _diffusion_family('mpnet', 'MPNet')


def load_predictions(runs_dir, model):
    run, setting, head = model
    if setting is None:
        df = pd.read_csv(os.path.join(runs_dir, run, 'predictions.csv'))
    else:
        files = sorted(glob.glob(os.path.join(runs_dir, run, 'fold*', f'preds_{setting}_{head}.csv')))
        if len(files) != 5:
            raise FileNotFoundError(f'expected 5 folds of preds_{setting}_{head}.csv in {run}, found {len(files)}')
        df = pd.concat(map(pd.read_csv, files))
    classes = [c for c in df.columns if c not in ('videoID', 'label')]
    df = df.set_index('videoID')
    return df['label'], df[classes].values.argmax(axis=1), classes


def macro_f1(y, pred, n_classes):
    cm = np.bincount(y * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))


def compare(clips, runs_dir, a, b, n_boot, rng):
    labels_a, pred_a, classes = load_predictions(runs_dir, a)
    labels_b, pred_b, classes_b = load_predictions(runs_dir, b)
    assert classes == classes_b
    ids = clips['videoID'].values
    pos_a = labels_a.index.get_indexer(ids)
    pos_b = labels_b.index.get_indexer(ids)
    assert (pos_a >= 0).all() and (pos_b >= 0).all(), 'predictions do not cover every clip'
    y = clips['label'].map({c: i for i, c in enumerate(classes)}).values
    pa, pb = pred_a[pos_a], pred_b[pos_b]
    n_classes = len(classes)

    delta_f1 = macro_f1(y, pb, n_classes) - macro_f1(y, pa, n_classes)
    delta_acc = (pb == y).mean() - (pa == y).mean()

    # Paired bootstrap over source videos
    groups = clips['source_video'].values
    unique_groups, group_idx = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_idx == g) for g in range(len(unique_groups))]
    boot_f1, boot_acc = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        boot_f1[i] = macro_f1(y[idx], pb[idx], n_classes) - macro_f1(y[idx], pa[idx], n_classes)
        boot_acc[i] = (pb[idx] == y[idx]).mean() - (pa[idx] == y[idx]).mean()

    def two_sided_p(samples):
        return min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean()))

    # Exact McNemar on discordant clips
    a_only = int(((pa == y) & (pb != y)).sum())
    b_only = int(((pb == y) & (pa != y)).sum())
    p_mcnemar = binomtest(b_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0

    folds_better = sum(
        macro_f1(y[m], pb[m], n_classes) > macro_f1(y[m], pa[m], n_classes)
        for m in (clips['fold'].values == k for k in sorted(clips['fold'].unique())))

    return {
        'delta_macro_f1': delta_f1, 'f1_ci_low': np.percentile(boot_f1, 2.5),
        'f1_ci_high': np.percentile(boot_f1, 97.5), 'p_f1_bootstrap': two_sided_p(boot_f1),
        'delta_accuracy': delta_acc, 'acc_ci_low': np.percentile(boot_acc, 2.5),
        'acc_ci_high': np.percentile(boot_acc, 97.5), 'p_mcnemar': p_mcnemar,
        'folds_better': f'{folds_better}/5',
    }


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def write_tables(df, out_dir, name='significance', label='tab:significance', what='ten'):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for _, r in df.iterrows():
        rows.append({
            'Comparison (A $\\rightarrow$ B)': r['comparison'],
            '$\\Delta$ macro-F1 [95\\% CI]': f'{r.delta_macro_f1:+.3f} [{r.f1_ci_low:+.3f}, {r.f1_ci_high:+.3f}]',
            '$p$ (Holm)': fmt_p(r.p_f1_holm),
            '$\\Delta$ acc. [95\\% CI]': f'{r.delta_accuracy:+.3f} [{r.acc_ci_low:+.3f}, {r.acc_ci_high:+.3f}]',
            '$p$ McNemar': fmt_p(r.p_mcnemar),
            'Folds B $>$ A': r.folds_better,
        })
    table = pd.DataFrame(rows)
    body = ' \\\\\n'.join(' & '.join(map(str, row)) for row in table.values)
    tex = ('% Generated by scripts/significance.py\n'
           '\\begin{table*}[t]\n\\centering\n\\small\n'
           '\\caption{Paired significance tests on clip-level predictions pooled over the five test folds. '
           'Confidence intervals and $p$-values come from a paired bootstrap (10{,}000 resamples of source '
           f'videos); macro-F1 $p$-values are Holm-corrected across the {what} comparisons. McNemar tests use '
           f'per-clip correctness.}}\n\\label{{{label}}}\n'
           '\\begin{tabular}{l' + 'c' * (table.shape[1] - 1) + '}\n\\toprule\n'
           + ' & '.join(table.columns) + ' \\\\\n\\midrule\n' + body + ' \\\\\n\\bottomrule\n'
           '\\end{tabular}\n\\end{table*}\n')
    with open(os.path.join(out_dir, f'{name}.tex'), 'w') as f:
        f.write(tex)

    md = table.copy()
    md.columns = [c.replace('$\\rightarrow$', '→').replace('$\\Delta$', 'Δ').replace('\\%', '%')
                  .replace('$p$', 'p').replace('$>$', '>') for c in md.columns]
    md.iloc[:, 0] = md.iloc[:, 0].str.replace('$\\rightarrow$', '→', regex=False)
    lines = ['| ' + ' | '.join(md.columns) + ' |', '|' + '---|' * md.shape[1]]
    lines += ['| ' + ' | '.join(map(str, row)) + ' |' for row in md.values]
    with open(os.path.join(out_dir, f'{name}.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def run_family(comparisons, clips, runs_dir, n_boot, rng):
    results = []
    for label, a, b in comparisons:
        try:
            r = compare(clips, runs_dir, a, b, n_boot, rng)
        except FileNotFoundError as e:
            print(f'skip "{label}": {e}')
            continue
        results.append({'comparison': label, 'model_a': '/'.join(map(str, a)), 'model_b': '/'.join(map(str, b)), **r})
        print(f'{label}: dF1={r["delta_macro_f1"]:+.3f} [{r["f1_ci_low"]:+.3f}, {r["f1_ci_high"]:+.3f}] '
              f'p={r["p_f1_bootstrap"]:.4f} folds={r["folds_better"]}', flush=True)
    df = pd.DataFrame(results)
    if len(df):
        df['p_f1_holm'] = holm(df['p_f1_bootstrap'].values)
    return df


def main(args):
    runs_dir = os.path.join(args.save_dir, 'runs')
    clips = pd.read_csv(os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv'))
    families = [
        ('significance', COMPARISONS, 'tab:significance', 'ten'),
        ('significance_caption_prediction', COMPARISONS_CAPTION_PREDICTION, 'tab:significance_predcap', 'six'),
        ('significance_diffusion', COMPARISONS_DIFFUSION, 'tab:significance_diffusion', 'ten'),
        ('significance_masking', COMPARISONS_MASKING, 'tab:significance_masking', 'five'),
        ('significance_caption_gain', COMPARISONS_CAPTION_GAIN, 'tab:significance_caption_gain', 'eight'),
        ('significance_temporal', COMPARISONS_TEMPORAL, 'tab:significance_temporal', 'nine'),
        ('significance_full_frame', COMPARISONS_FULL_FRAME, 'tab:significance_full_frame', 'three'),
        ('significance_vlm', COMPARISONS_VLM, 'tab:significance_vlm', 'eight'),
        ('significance_video_variants', COMPARISONS_VIDEO_VARIANTS, 'tab:significance_video_variants', 'twelve'),
    ]
    for i, (name, comparisons, label, what) in enumerate(families):
        if args.families and name not in args.families:
            continue
        df = run_family(comparisons, clips, runs_dir, args.n_boot, np.random.default_rng(args.seed + i))
        if df.empty:
            print(f'{name}: no comparison available yet')
            continue
        df.to_csv(os.path.join(runs_dir, f'{name}.csv'), index=False)
        write_tables(df, args.out_dir, name, label, what)
        print(f'Saved {runs_dir}/{name}.csv and {args.out_dir}/{name}.(tex|md)')


if __name__ == '__main__':
    root = os.path.join(os.path.dirname(__file__), '..')
    parser = argparse.ArgumentParser(description='Paired significance tests for the key comparisons')
    parser.add_argument('--save_dir', default=os.path.join(root, 'data'))
    parser.add_argument('--out_dir', default=os.path.join(root, 'paper', 'tables'))
    parser.add_argument('--n_boot', type=int, default=10000)
    parser.add_argument('--families', nargs='*', default=[], help='Only run these families (default: all)')
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
