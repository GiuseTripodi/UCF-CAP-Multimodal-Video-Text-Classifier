"""
Uncertainty quantification of the fusion heads: does a caption (generated or human) change how
uncertain the classifier is, compared with video only?

Two measures, on clip-level predictions pooled over the 5 grouped CV test folds:

1. Split conformal prediction (as in Dey et al., arXiv 2502.00568). Per fold, the non-conformity
   scores of the fold's validation clips (grouped, disjoint from test) give the threshold q at level
   ceil((n+1)(1-alpha))/n; each test clip gets the prediction set C(x) = {y : s(x, y) <= q}.
   Score LAC s = 1 - p_y (main) and APS (robustness). Uncertainty = set size |C| (normalised |C|/K).
   Coverage is guaranteed marginally at 1 - alpha when calibration and test are exchangeable; the
   human_to_gen setting (calibrated on human captions, tested on generated ones) breaks this on purpose.
2. Predictive uncertainty from the 3-seed ensemble: total entropy H(mean_s p_s), aleatoric
   mean_s H(p_s), epistemic = mutual information (their difference), all divided by log K;
   NLL, Brier, ECE, AUROC of entropy for detecting errors, area under the risk-coverage curve.

Paired comparisons between conditions (same clips): mean difference with a 95% CI from a bootstrap
over source videos (as scripts/significance.py), Wilcoxon signed-rank test, Holm within each family.

Inputs: data/runs/<run>/fold*/preds_<setting>_<head>{,_val}.csv and probs_<setting>_<head>_seeds.npz,
        written by src/fusion/train_fusion.py --save_uq
Usage:  python scripts/uncertainty.py --run fusion_clip_l14_uq [--out_dir data/uq]
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.lines
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.stats import beta, wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.make_paper_assets import INK, INK_2, save, style, write_table
from scripts.significance import fmt_p, holm

HEADS = [('text', 'Text only'), ('concat', 'Concat.'), ('add', 'Addition'), ('gated', 'Gated')]
# (key, row label, setting, head)
CONDITIONS = ([('video', 'Video only', 'human', 'video')]
              + [(f'gen_{h}', f'Generated · {n}', 'generated', h) for h, n in HEADS]
              + [(f'hum_{h}', f'Predefined · {n}', 'human', h) for h, n in HEADS]
              + [(f'shift_{h}', f'Predefined→generated · {n}', 'human_to_gen', h) for h, n in HEADS])
PALETTE = {'video': '#d6bea6', 'gen': '#7db4ca', 'hum': '#2c6584', 'shift': '#b9b7b0'}
MARKER = {'video': 's', 'gen': 'o', 'hum': 'D', 'shift': 'v'}
LEGEND = {'video': 'Video only', 'gen': '+ Generated', 'hum': '+ Predefined', 'shift': 'Train predefined, test generated'}


# ----------------------------------------------------------------------------- loading

def load_condition(run_dir, setting, head):
    """Per fold: test and val probabilities (seed mean), per-seed test probabilities, labels, ids."""
    folds = []
    for fold_dir in sorted(glob.glob(os.path.join(run_dir, 'fold*'))):
        test = pd.read_csv(os.path.join(fold_dir, f'preds_{setting}_{head}.csv'))
        val = pd.read_csv(os.path.join(fold_dir, f'preds_{setting}_{head}_val.csv'))
        seeds = np.load(os.path.join(fold_dir, f'probs_{setting}_{head}_seeds.npz'), allow_pickle=True)
        classes = list(test.columns[2:])
        idx = {c: i for i, c in enumerate(classes)}
        assert (seeds['videoID_test'] == test['videoID'].values).all()
        folds.append({'fold': int(fold_dir[-1]), 'classes': classes, 'id': test['videoID'].values,
                      'p': test[classes].values, 'y': test['label'].map(idx).values,
                      'p_val': val[classes].values, 'y_val': val['label'].map(idx).values,
                      'p_seeds': seeds['test']})
    if len(folds) != 5:
        raise FileNotFoundError(f'{run_dir}: expected 5 folds for {setting}/{head}, found {len(folds)}')
    return folds


# ----------------------------------------------------------------------------- conformal prediction

def scores(p, y, kind):
    """Non-conformity score of label y (vector) or of every label (y=None, returns N x K)."""
    if kind == 'lac':
        s = 1 - p
    else:  # APS: mass of all labels at least as likely as the label, inclusive
        order = np.argsort(-p, axis=1)
        cum = np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
        s = np.empty_like(p)
        np.put_along_axis(s, order, cum, axis=1)
    return s if y is None else s[np.arange(len(y)), y]


def conformal_sets(fold, alpha, kind):
    cal = scores(fold['p_val'], fold['y_val'], kind)
    n = len(cal)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    q = np.quantile(cal, level, method='higher')
    return scores(fold['p'], None, kind) <= q, n


def vovk_interval(n, alpha):
    """Distribution of the coverage of split conformal given a calibration set of size n (Vovk, 2012):
    Beta(n + 1 - l, l), l = floor((n + 1) alpha). Returns its 2.5% and 97.5% quantiles."""
    l = int(np.floor((n + 1) * alpha))
    return beta.ppf([0.025, 0.975], n + 1 - l, l)


def conformal_clip_level(folds, alpha=0.1, kind='lac'):
    """Pooled per-clip set membership and set sizes, plus per-fold summaries."""
    rows, per_fold, n_cal = [], [], []
    for f in folds:
        sets, n = conformal_sets(f, alpha, kind)
        n_cal.append(n)
        size = sets.sum(1)
        covered = sets[np.arange(len(f['y'])), f['y']]
        correct = f['p'].argmax(1) == f['y']
        rows.append(pd.DataFrame({'videoID': f['id'], 'fold': f['fold'], 'y': f['y'], 'size': size,
                                  'covered': covered, 'correct': correct}))
        per_fold.append({'coverage': covered.mean(), 'size': size.mean()})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(per_fold), int(np.mean(n_cal))


def conformal_summary(clip, per_fold, k):
    s = clip['size']
    class_cov = clip.groupby('y')['covered'].mean()
    return {
        'coverage': clip['covered'].mean(), 'coverage_std': per_fold['coverage'].std(),
        'size': s.mean(), 'size_std': per_fold['size'].std(), 'uncertainty': (s / k).mean(),
        'singleton': (s == 1).mean(), 'empty': (s == 0).mean(),
        'size_correct': s[clip['correct']].mean(), 'size_wrong': s[~clip['correct']].mean(),
        'coverage_singleton': clip.loc[s == 1, 'covered'].mean(),
        'min_class_coverage': class_cov.min(), 'min_class': class_cov.idxmin(),
    }


# ----------------------------------------------------------------------------- predictive uncertainty

def entropy(p, axis=-1):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis)


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def risk_coverage(conf, correct):
    """Error rate of the most confident fraction of clips, for every coverage level."""
    order = np.argsort(-conf)
    err = np.cumsum(~correct[order]) / np.arange(1, len(conf) + 1)
    return np.arange(1, len(conf) + 1) / len(conf), err


def predictive_clip_level(folds):
    rows = []
    for f in folds:
        k = f['p'].shape[1]
        ps = f['p_seeds']                         # S x N x K
        p = ps.mean(0)
        assert np.allclose(p, f['p'], atol=1e-4), 'seed probabilities do not average to the saved predictions'
        total, alea = entropy(p) / np.log(k), entropy(ps).mean(0) / np.log(k)
        rows.append(pd.DataFrame({
            'videoID': f['id'], 'fold': f['fold'], 'y': f['y'], 'conf': p.max(1),
            'correct': p.argmax(1) == f['y'], 'entropy': total, 'aleatoric': alea,
            'epistemic': np.maximum(total - alea, 0),
            'nll': -np.log(np.clip(p[np.arange(len(f['y'])), f['y']], 1e-12, 1)),
            'brier': ((p - np.eye(k)[f['y']]) ** 2).sum(1)}))
    return pd.concat(rows, ignore_index=True)


def predictive_summary(clip):
    cov, err = risk_coverage(clip['conf'].values, clip['correct'].values)
    per_fold = clip.groupby('fold')['entropy'].mean()
    return {
        'accuracy': clip['correct'].mean(), 'nll': clip['nll'].mean(), 'brier': clip['brier'].mean(),
        'ece': ece(clip['conf'].values, clip['correct'].values),
        'entropy': clip['entropy'].mean(), 'entropy_std': per_fold.std(),
        'aleatoric': clip['aleatoric'].mean(), 'epistemic': clip['epistemic'].mean(),
        'entropy_correct': clip.loc[clip['correct'], 'entropy'].mean(),
        'entropy_wrong': clip.loc[~clip['correct'], 'entropy'].mean(),
        'auroc_error': roc_auc_score(~clip['correct'], clip['entropy']),
        'aurc': np.trapezoid(err, cov),
    }


# ----------------------------------------------------------------------------- paired tests

def paired_test(a, b, groups, n_boot, rng):
    """Mean of b - a over clips, bootstrap CI over source videos, Wilcoxon signed-rank p."""
    d = b - a
    uniq, g = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(g, weights=d), np.bincount(g)
    w = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
                  for _ in range(n_boot)])
    boot = (w @ sums) / (w @ counts)
    p_boot = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    p_wil = wilcoxon(d, zero_method='zsplit').pvalue if np.any(d != 0) else 1.0
    return {'delta': d.mean(), 'ci_low': np.percentile(boot, 2.5), 'ci_high': np.percentile(boot, 97.5),
            'p_bootstrap': p_boot, 'p_wilcoxon': p_wil}


COMPARISONS = ([('video', f'gen_{h}') for h, _ in HEADS[1:]] + [('video', f'hum_{h}') for h, _ in HEADS[1:]]
               + [(f'gen_{h}', f'hum_{h}') for h, _ in HEADS])


def significance(conformal, predictive, clips, n_boot, seed):
    groups = clips.set_index('videoID')['source_video']
    label = {key: name for key, name, *_ in CONDITIONS}
    out = []
    for i, (metric, data, col) in enumerate([('Set size', conformal, 'size'),
                                             ('Normalised entropy', predictive, 'entropy')]):
        rng = np.random.default_rng(seed + i)
        rows = []
        for a, b in COMPARISONS:
            da, db = data[a].set_index('videoID'), data[b].set_index('videoID')
            db = db.loc[da.index]
            r = paired_test(da[col].values.astype(float), db[col].values.astype(float),
                            groups.loc[da.index].values, n_boot, rng)
            rows.append({'metric': metric, 'comparison': f'{label[a]} → {label[b]}', **r})
        df = pd.DataFrame(rows)
        df['p_bootstrap_holm'] = holm(df['p_bootstrap'].values)
        df['p_wilcoxon_holm'] = holm(df['p_wilcoxon'].values)
        out.append(df)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- outputs

def tables(conf, pred, robust, sig, alpha, n_cal, out):
    lo, hi = vovk_interval(n_cal, alpha)
    rows = []
    for key, name, *_ in CONDITIONS:
        c = conf[key]
        rows.append({'Condition': name,
                     'Coverage': f'{c["coverage"]:.3f} $\\pm$ {c["coverage_std"]:.3f}',
                     '$|C|$': f'{c["size"]:.2f} $\\pm$ {c["size_std"]:.2f}',
                     '$|C|/K$': f'{c["uncertainty"]:.3f}',
                     'Singleton (\\%)': f'{100 * c["singleton"]:.1f}',
                     '$|C|$ correct / wrong': f'{c["size_correct"]:.2f} / {c["size_wrong"]:.2f}',
                     'Min. class cov.': f'{c["min_class_coverage"]:.2f}'})
    write_table(pd.DataFrame(rows), 'uq_conformal',
                f'Split conformal prediction ($\\alpha={alpha}$, LAC score, calibrated on each fold\'s validation '
                'clips), pooled over the five test folds. Coverage and mean set size $|C|$ are mean $\\pm$ std '
                'over folds; $|C|/K$ is the normalised set size ($K=12$).',
                'tab:uq_conformal', out,
                notes=f'With about {n_cal} calibration clips per fold, the coverage of a single fold is expected '
                      f'to fall in [{lo:.3f}, {hi:.3f}] (95\\%, Vovk 2012) when calibration and test are '
                      'exchangeable. The predefined$\\rightarrow$generated rows are calibrated on predefined captions '
                      'and tested on generated ones, which violates this assumption.', wide=True)

    rows = []
    for key, name, *_ in CONDITIONS:
        p = pred[key]
        rows.append({'Condition': name, 'Acc.': f'{p["accuracy"]:.3f}',
                     'Entropy': f'{p["entropy"]:.3f} $\\pm$ {p["entropy_std"]:.3f}',
                     'Aleatoric': f'{p["aleatoric"]:.3f}', 'Epistemic': f'{p["epistemic"]:.4f}',
                     'Entropy correct / wrong': f'{p["entropy_correct"]:.2f} / {p["entropy_wrong"]:.2f}',
                     'NLL': f'{p["nll"]:.2f}', 'Brier': f'{p["brier"]:.3f}', 'ECE': f'{p["ece"]:.3f}',
                     'AUROC err.': f'{p["auroc_error"]:.3f}', 'AURC': f'{p["aurc"]:.3f}'})
    write_table(pd.DataFrame(rows), 'uq_predictive',
                'Predictive uncertainty of the 3-seed ensemble, pooled over the five test folds. Entropies are '
                'divided by $\\log K$; total = aleatoric (mean entropy of the seeds) + epistemic (mutual '
                'information). AUROC err.: entropy as a detector of misclassified clips; AURC: area under the '
                'risk--coverage curve (lower is better).', 'tab:uq_predictive', out, wide=True)

    rows = []
    for key, name, *_ in CONDITIONS:
        rows.append({'Condition': name, **{f'{lbl}': f'{robust[key][(a, k)]["coverage"]:.3f} / '
                                                     f'{robust[key][(a, k)]["size"]:.2f}'
                                           for (a, k), lbl in ROBUST.items()}})
    write_table(pd.DataFrame(rows), 'uq_conformal_robustness',
                'Conformal coverage / mean set size under other error rates and the APS score.',
                'tab:uq_conformal_robustness', out)

    rows = [{'Measure': r.metric, 'Comparison (A $\\rightarrow$ B)': r.comparison.replace('→', '$\\rightarrow$'),
             '$\\Delta$ (B $-$ A) [95\\% CI]': f'{r.delta:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]',
             '$p$ bootstrap (Holm)': fmt_p(r.p_bootstrap_holm), '$p$ Wilcoxon (Holm)': fmt_p(r.p_wilcoxon_holm)}
            for r in sig.itertuples()]
    write_table(pd.DataFrame(rows), 'uq_significance',
                'Paired comparisons of per-clip uncertainty (conformal set size, $\\alpha=0.1$; normalised '
                'predictive entropy). CIs from a bootstrap over source videos (10{,}000 resamples); $p$-values '
                'Holm-corrected within each measure (ten comparisons).', 'tab:uq_significance', out, wide=True)


ROBUST = {(0.05, 'lac'): 'LAC $\\alpha$=0.05', (0.1, 'lac'): 'LAC $\\alpha$=0.1', (0.2, 'lac'): 'LAC $\\alpha$=0.2',
          (0.1, 'aps'): 'APS $\\alpha$=0.1'}


def dot_panel(ax, values, stds, title, xlabel, ref=None):
    """Rows = fusion heads; one marker per caption condition; video only as a dashed line."""
    offsets = {'gen': -0.22, 'hum': 0.0, 'shift': 0.22}
    for i, (h, _) in enumerate(HEADS):
        for group, off in offsets.items():
            key = f'{group}_{h}'
            ax.errorbar(values[key], i + off, xerr=stds.get(key, 0), fmt=MARKER[group], color=PALETTE[group],
                        markersize=3.6, markeredgecolor=INK_2, markeredgewidth=0.5, elinewidth=0.9, capsize=0,
                        ecolor=PALETTE[group], zorder=3)
    ax.axvline(values['video'], color=PALETTE['video'], linestyle=(0, (3, 2)), linewidth=1.0, zorder=1)
    if ref is not None:
        ax.axvline(ref, color=INK_2, linestyle=':', linewidth=0.7, zorder=1)
    ax.set_yticks(np.arange(len(HEADS)), [n for _, n in HEADS], fontsize=7)
    ax.set_ylim(len(HEADS) - 0.5, -0.5)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    ax.set_title(title, loc='left', fontsize=8, color=INK)
    ax.set_xlabel(xlabel)


def figures(conf, pred, conf_clip, pred_clip, alpha, out):
    style()
    # (a) mean set size, (b) coverage, (c) predictive entropy
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.6), gridspec_kw={'wspace': 0.42})
    dot_panel(axes[0], {k: v['size'] for k, v in conf.items()}, {k: v['size_std'] for k, v in conf.items()},
              '(a) Conformal set size', 'Mean $|C|$')
    dot_panel(axes[1], {k: v['coverage'] for k, v in conf.items()},
              {k: v['coverage_std'] for k, v in conf.items()}, '(b) Coverage', 'Empirical coverage', ref=1 - alpha)
    dot_panel(axes[2], {k: v['entropy'] for k, v in pred.items()}, {k: v['entropy_std'] for k, v in pred.items()},
              '(c) Predictive entropy', 'Entropy / log $K$')
    for ax in axes[1:]:
        ax.set_yticklabels([])
    handles = [matplotlib.lines.Line2D([], [], color=PALETTE['video'], linestyle=(0, (3, 2)), linewidth=1.0)]
    handles += [matplotlib.lines.Line2D([], [], marker=MARKER[g], color=PALETTE[g], linestyle='', markersize=3.6,
                                        markeredgecolor=INK_2, markeredgewidth=0.5) for g in ('gen', 'hum', 'shift')]
    handles.append(matplotlib.lines.Line2D([], [], color=INK_2, linestyle=':', linewidth=0.7))
    fig.legend(handles, [LEGEND[g] for g in ('video', 'gen', 'hum', 'shift')] + [f'Target {1 - alpha:.1f}'],
               ncol=5, loc='lower center', bbox_to_anchor=(0.5, 0.98), fontsize=7, handletextpad=0.3,
               columnspacing=1.2)
    save(fig, 'fig_uq_summary', out)

    # Set-size distribution, main conditions (additive fusion)
    main = [('video', 'Video only'), ('gen_add', '+ Generated'), ('hum_add', '+ Predefined')]
    bins = [(1, '1'), (2, '2'), (3, '3'), (4, '4'), (5, '5–6'), (7, '≥7')]
    edges = [1, 2, 3, 4, 5, 7, 99]
    cmap = plt.get_cmap('Blues')
    fig, ax = plt.subplots(figsize=(3.4, 1.3))
    for i, (key, name) in enumerate(main):
        s = conf_clip[key]['size'].values
        left = (s == 0).mean()
        for j, (_, lbl) in enumerate(bins):
            frac = ((s >= edges[j]) & (s < edges[j + 1])).mean()
            ax.barh(i, frac, left=left, color=cmap(0.25 + 0.13 * j), edgecolor='white', linewidth=0.5,
                    label=lbl if i == 0 else None)
            if frac > 0.06:
                ax.text(left + frac / 2, i, f'{100 * frac:.0f}', ha='center', va='center', fontsize=6,
                        color='white' if j >= 3 else INK)
            left += frac
    ax.set_yticks(range(len(main)), [n for _, n in main])
    ax.set_ylim(len(main) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel('Share of test clips')
    ax.grid(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(title='$|C|$', ncol=6, loc='lower center', bbox_to_anchor=(0.45, 0.98), fontsize=6.5,
              title_fontsize=6.5, handlelength=1.0, columnspacing=0.8)
    save(fig, 'fig_uq_setsize', out)

    # Risk-coverage curves
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    for key, name in main:
        c = pred_clip[key]
        cov, err = risk_coverage(c['conf'].values, c['correct'].values)
        group = key.split('_')[0]
        ax.plot(cov, err, color=PALETTE[group], linewidth=1.3, label=f'{name} (AURC {pred[key]["aurc"]:.3f})')
    ax.set_xlabel('Coverage (most confident clips kept)')
    ax.set_ylabel('Error rate')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.legend(fontsize=6.5, loc='upper left')
    save(fig, 'fig_uq_risk_coverage', out)


def main(args):
    run_dir = os.path.join(args.save_dir, 'runs', args.run)
    clips = pd.read_csv(os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv'))
    os.makedirs(args.out_dir, exist_ok=True)

    conf, pred, conf_clip, pred_clip, robust = {}, {}, {}, {}, {}
    n_cal = None
    for key, name, setting, head in CONDITIONS:
        folds = load_condition(run_dir, setting, head)
        k = folds[0]['p'].shape[1]
        clip, per_fold, n_cal = conformal_clip_level(folds, args.alpha, 'lac')
        conf_clip[key], conf[key] = clip, conformal_summary(clip, per_fold, k)
        pred_clip[key] = predictive_clip_level(folds)
        pred[key] = predictive_summary(pred_clip[key])
        robust[key] = {}
        for a, kind in ROBUST:
            c, pf, _ = conformal_clip_level(folds, a, kind)
            robust[key][(a, kind)] = conformal_summary(c, pf, k)
        print(f'{name:34s} cov={conf[key]["coverage"]:.3f} |C|={conf[key]["size"]:.2f} '
              f'single={conf[key]["singleton"]:.2f} | acc={pred[key]["accuracy"]:.3f} '
              f'H={pred[key]["entropy"]:.3f} (alea {pred[key]["aleatoric"]:.3f}, epi {pred[key]["epistemic"]:.4f}) '
              f'ECE={pred[key]["ece"]:.3f} AURC={pred[key]["aurc"]:.3f}', flush=True)

    sig = significance(conf_clip, pred_clip, clips, args.n_boot, args.seed)
    print(sig[['metric', 'comparison', 'delta', 'ci_low', 'ci_high', 'p_bootstrap_holm', 'p_wilcoxon_holm']]
          .to_string(index=False, float_format=lambda x: f'{x:+.3f}'))

    pd.DataFrame(conf).T.to_csv(os.path.join(args.out_dir, 'uq_conformal.csv'))
    pd.DataFrame(pred).T.to_csv(os.path.join(args.out_dir, 'uq_predictive.csv'))
    sig.to_csv(os.path.join(args.out_dir, 'uq_significance.csv'), index=False)
    pd.concat({k: v for k, v in conf_clip.items()}).to_csv(os.path.join(args.out_dir, 'uq_conformal_clips.csv'))
    tables(conf, pred, robust, sig, args.alpha, n_cal, args.out_dir)
    figures(conf, pred, conf_clip, pred_clip, args.alpha, args.out_dir)
    print(f'Saved to {args.out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Conformal and predictive uncertainty of the fusion heads')
    parser.add_argument('--run', default='fusion_clip_l14_uq')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    parser.add_argument('--out_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data', 'uq'))
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--n_boot', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
