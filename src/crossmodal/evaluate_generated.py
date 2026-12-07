"""
Protocol A: train on real caption embeddings, test with generated ones.

For one CV fold, the additive fusion head of src/fusion/train_fusion.py is trained on CLIP video
features + the REAL frozen caption embeddings of the training clips (selected on real validation
captions, 3 seeds). The same trained heads are then tested with different caption inputs:

  real            the clip's real caption embedding (upper bound)
  regression      the regression predictor (src/crossmodal/predict_caption_embedding.py)
  diffusion       diffusion samples (src/crossmodal/diffusion_caption.py), class probabilities
                  averaged over the K samples
  diffusion_mean  the mean of the K diffusion samples as a single embedding
  mean_caption    the mean training caption embedding for every clip (no caption information;
                  video-only reference for a head trained this way)

Output: <save_dir>/runs/realtrained_<enc>/fold<k>/results.json and preds_real_trained_<input>.csv,
in the format read by scripts/aggregate_results.py and scripts/significance.py.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch.nn.functional as F
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from data_loader.ucf_cap_cv import class_names, load_split
from src.fusion.train_fusion import predict_head, train_head
from src.utils.metrics import classification_metrics, save_json


def main(args):
    clips_csv = os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv')
    classes = class_names(clips_csv)
    df = load_split(clips_csv, args.fold, 'all')
    labels = df['label'].map({c: i for i, c in enumerate(classes)}).values
    runs = os.path.join(args.save_dir, 'runs')

    video = np.load(os.path.join(runs, args.video_run, 'features.npz'), allow_pickle=True)['features']
    real = np.load(os.path.join(runs, 'caption_embeddings', f'{args.encoder}.npz'), allow_pickle=True)['emb']
    regression = np.load(os.path.join(runs, f'caption_pred_{args.encoder}', f'fold{args.fold}', 'embeddings.npz'),
                         allow_pickle=True)['emb_caption']
    diff = np.load(os.path.join(runs, f'caption_diff_{args.encoder}', f'fold{args.fold}', 'samples.npz'),
                   allow_pickle=True)

    tr, va, te = (df['split'].values == s for s in ('train', 'val', 'test'))
    held_ids = pd.Index(diff['videoID'])
    samples_te = diff['samples'][held_ids.get_indexer(df['videoID'].values[te])]      # (n_test, K, dim)
    assert (held_ids.get_indexer(df['videoID'].values[te]) >= 0).all()

    # Standardise with training statistics of the video and of the REAL captions
    v_mean, v_std = video[tr].mean(0), video[tr].std(0) + 1e-6
    t_mean, t_std = real[tr].mean(0), real[tr].std(0)
    keep = t_std > 1e-6          # MPNet has a dimension that is constant over the training captions:
    t_std = np.where(keep, t_std, 1.0)   # dividing by ~0 would blow up any input that is not constant there
    v = (video - v_mean) / v_std
    std_text = lambda x: (x - t_mean) / t_std * keep

    sample_mean = F.normalize(torch.as_tensor(samples_te.mean(1)), dim=-1).numpy()
    test_inputs = {
        'real': [std_text(real[te])],
        'regression': [std_text(regression[te])],
        'diffusion': [std_text(samples_te[:, k]) for k in range(samples_te.shape[1])],
        'diffusion_mean': [std_text(sample_mean)],
        'mean_caption': [np.zeros((te.sum(), real.shape[1]))],     # standardised mean caption
    }

    head_args = argparse.Namespace(epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                                   lr=args.lr, weight_decay=args.weight_decay,
                                   modality_dropout=args.modality_dropout)
    train = (v[tr], std_text(real[tr]), labels[tr])
    val = (v[va], std_text(real[va]), labels[va])

    out_dir = os.path.join(runs, f'realtrained_{args.encoder}', f'fold{args.fold}')
    os.makedirs(out_dir, exist_ok=True)
    results, probs = [], {name: [] for name in test_inputs}
    for seed in range(args.n_seeds):
        model, _ = train_head('add', train, val, len(classes), head_args, seed)
        for name, inputs in test_inputs.items():
            p = np.mean([predict_head(model, v[te], x) for x in inputs], axis=0)
            probs[name].append(p)
            metrics = classification_metrics(labels[te], p, classes)
            results.append({'setting': 'real_trained', 'head': name, 'seed': seed, 'mean_video_gate': None,
                            **metrics})
            print(f'fold {args.fold} [{args.encoder}] seed {seed} {name:14s} f1={metrics["macro_f1"]:.4f}',
                  flush=True)

    for name, p in probs.items():
        preds = pd.DataFrame(np.mean(p, axis=0), columns=classes)
        preds.insert(0, 'label', df['label'].values[te])
        preds.insert(0, 'videoID', df['videoID'].values[te])
        preds.to_csv(os.path.join(out_dir, f'preds_real_trained_{name}.csv'), index=False)
    save_json(results, os.path.join(out_dir, 'results.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train on real caption embeddings, test on generated ones')
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--encoder', choices=['clip', 'mpnet'], default='clip')
    parser.add_argument('--video_run', default='video_clip_l14')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--n_seeds', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--modality_dropout', type=float, default=0.2)
    main(parser.parse_args())
