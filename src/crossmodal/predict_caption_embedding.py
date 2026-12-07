"""
Cross-modal caption prediction: learn to predict the embedding of the human caption from video.

For one CV fold this
  1. trains a predictor (MLP) from frozen CLIP video features to the frozen text embedding of
     the predefined caption (src/crossmodal/embed_captions.py), with a cosine + contrastive loss;
  2. cross-fits it on the training clips (inner grouped k-fold), so every training clip gets a
     prediction from a model that never saw it, while val/test clips are predicted by a model
     trained on all training clips. The fusion head therefore sees equally (im)perfect
     predictions at train and test time;
  3. writes "text runs" in the format src/fusion/train_fusion.py reads (embeddings.npz):
       caption_pred_<enc>   emb_caption = predicted caption embedding
       caption_true_<enc>   emb_caption = true caption embedding (upper bound, same space)
       control_videocopy    emb_caption = the video features again (capacity control)
  4. trains the auxiliary-loss control: a video-only classifier that also predicts the caption
     embedding as a side task, against the same network without that task
     (<save_dir>/runs/aux_caption_<enc>/fold<k>/results.json, read by aggregate_results.py);
  5. reports caption retrieval quality on the test fold and the nearest training caption for
     every test clip (retrieved_captions.csv).
"""
import argparse
import copy
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from data_loader.ucf_cap_cv import class_names, load_split
from src.utils.metrics import classification_metrics, save_json


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Predictor(nn.Module):
    """Video features -> shared hidden layer -> caption embedding (and optionally class logits)."""

    def __init__(self, in_dim, out_dim, num_classes=0, hidden=512):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.3))
        self.caption = nn.Linear(hidden, out_dim)
        self.classifier = nn.Linear(hidden, num_classes) if num_classes else None

    def forward(self, x):
        h = self.body(x)
        logits = self.classifier(h) if self.classifier is not None else None
        return self.caption(h), logits


def caption_loss(pred, target, temperature):
    """1 - cosine, plus symmetric InfoNCE against the other captions of the batch.
    Identical captions (clips of one video often share one) are not treated as negatives."""
    pred, target = F.normalize(pred, dim=-1), F.normalize(target, dim=-1)
    cosine = 1 - (pred * target).sum(-1).mean()
    logits = pred @ target.T / temperature
    duplicates = (target @ target.T > 0.999) & ~torch.eye(len(target), dtype=torch.bool)
    logits = logits.masked_fill(duplicates, float('-inf'))
    labels = torch.arange(len(target))
    nce = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    return cosine + nce


def train_model(x_tr, y_tr, x_va, y_va, args, seed, labels_tr=None, labels_va=None, n_classes=0,
                aux_weight=1.0):
    """
    Caption predictor if n_classes == 0 (selected on val cosine), otherwise a classifier with the
    caption embedding as auxiliary target weighted by aux_weight (selected on val macro F1).
    """
    set_seed(seed)
    model = Predictor(x_tr.shape[1], y_tr.shape[1], n_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    x_tr, y_tr, x_va, y_va = (torch.tensor(a, dtype=torch.float) for a in (x_tr, y_tr, x_va, y_va))
    if n_classes:
        weights = torch.tensor(len(labels_tr) / (n_classes * np.bincount(labels_tr, minlength=n_classes)),
                               dtype=torch.float)
        labels_tr_t = torch.tensor(labels_tr)

    best, best_state, patience = -np.inf, None, 0
    for epoch in range(args.epochs):
        model.train()
        for idx in torch.randperm(len(x_tr)).split(args.batch_size):
            if len(idx) < 2:
                continue
            pred, logits = model(x_tr[idx])
            loss = aux_weight * caption_loss(pred, y_tr[idx], args.temperature) if aux_weight else 0
            if n_classes:
                loss = loss + F.cross_entropy(logits, labels_tr_t[idx], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred, logits = model(x_va)
        if n_classes:
            score = classification_metrics(labels_va, torch.softmax(logits, 1).numpy(),
                                           list(range(n_classes)))['macro_f1']
        else:
            score = F.cosine_similarity(pred, y_va).mean().item()
        if score > best:
            best, best_state, patience = score, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model, x):
    with torch.no_grad():
        pred, logits = model(torch.tensor(x, dtype=torch.float))
    probs = torch.softmax(logits, 1).numpy() if logits is not None else None
    return F.normalize(pred, dim=-1).numpy(), probs


def retrieval(pred, target):
    """Rank of each clip's own caption among the test fold's captions (duplicates count as hits)."""
    sims = pred @ target.T
    own = (sims * np.eye(len(target))).sum(1, keepdims=True)
    same_caption = target @ target.T > 0.999
    rank = 1 + ((sims > own) & ~same_caption).sum(1)
    return {'recall@1': float((rank <= 1).mean()), 'recall@5': float((rank <= 5).mean()),
            'recall@10': float((rank <= 10).mean()), 'median_rank': float(np.median(rank)),
            'gallery_size': int(len(target)), 'mean_cosine': float((pred * target).sum(1).mean())}


def write_text_run(save_dir, name, fold, df, labels, classes, emb):
    out = os.path.join(save_dir, 'runs', name, f'fold{fold}')
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'embeddings.npz'), classes=np.array(classes), videoID=df['videoID'].values,
             split=df['split'].values, label=labels, emb_caption=emb.astype(np.float32))


def main(args):
    clips_csv = os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv')
    classes = class_names(clips_csv)
    df = load_split(clips_csv, args.fold, 'all')
    labels = df['label'].map({c: i for i, c in enumerate(classes)}).values

    video = np.load(os.path.join(args.save_dir, 'runs', args.video_run, 'features.npz'), allow_pickle=True)
    text = np.load(os.path.join(args.save_dir, 'runs', 'caption_embeddings', f'{args.encoder}.npz'),
                   allow_pickle=True)
    assert (video['videoID'] == df['videoID'].values).all() and (text['videoID'] == df['videoID'].values).all()
    targets = text['emb']

    tr, va, te = (df['split'].values == s for s in ('train', 'val', 'test'))
    mean, std = video['features'][tr].mean(0), video['features'][tr].std(0) + 1e-6
    x = (video['features'] - mean) / std

    # Cross-fitted predictions for the training clips
    predicted = np.zeros_like(targets)
    train_idx = np.flatnonzero(tr)
    inner = StratifiedGroupKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
    for i, (fit, held) in enumerate(inner.split(train_idx, labels[tr], df['source_video'].values[tr])):
        model = train_model(x[train_idx[fit]], targets[train_idx[fit]], x[va], targets[va], args, args.seed + i)
        predicted[train_idx[held]] = predict(model, x[train_idx[held]])[0]

    # Validation and test clips: predictor trained on all training clips
    model = train_model(x[tr], targets[tr], x[va], targets[va], args, args.seed)
    for mask in (va, te):
        predicted[mask] = predict(model, x[mask])[0]

    enc = args.encoder
    write_text_run(args.save_dir, f'caption_pred_{enc}', args.fold, df, labels, classes, predicted)
    write_text_run(args.save_dir, f'caption_true_{enc}', args.fold, df, labels, classes, targets)
    if enc == 'clip':  # the control does not depend on the encoder; write it once
        write_text_run(args.save_dir, 'control_videocopy', args.fold, df, labels, classes, video['features'])

    # Prediction quality: retrieval on the test fold, and train (cross-fitted) vs test cosine
    quality = {'test': retrieval(predicted[te], targets[te]),
               'train_crossfit_mean_cosine': float((predicted[tr] * targets[tr]).sum(1).mean()),
               'val_mean_cosine': float((predicted[va] * targets[va]).sum(1).mean())}
    out_dir = os.path.join(args.save_dir, 'runs', f'caption_pred_{enc}', f'fold{args.fold}')
    save_json(quality, os.path.join(out_dir, 'prediction_quality.json'))

    # Readable output: nearest training caption to each test prediction
    nearest = (predicted[te] @ targets[tr].T).argmax(1)
    pd.DataFrame({
        'videoID': df['videoID'].values[te], 'label': df['label'].values[te],
        'predefined_caption': df['caption'].values[te],
        'retrieved_caption': df['caption'].values[tr][nearest],
        'retrieved_label': df['label'].values[tr][nearest],
        'cosine_to_true': (predicted[te] * targets[te]).sum(1),
    }).to_csv(os.path.join(out_dir, 'retrieved_captions.csv'), index=False)
    print(f'fold {args.fold} [{enc}] test R@1={quality["test"]["recall@1"]:.3f} '
          f'R@5={quality["test"]["recall@5"]:.3f} cos={quality["test"]["mean_cosine"]:.3f} '
          f'(train cross-fit cos={quality["train_crossfit_mean_cosine"]:.3f})', flush=True)

    # Auxiliary-loss control: same network, with and without the caption side task
    results = []
    for head, aux_weight in (('singletask', 0.0), ('multitask', args.aux_weight)):
        seed_probs = []
        for seed in range(args.n_seeds):
            model = train_model(x[tr], targets[tr], x[va], targets[va], args, seed, labels[tr], labels[va],
                                len(classes), aux_weight)
            probs = predict(model, x[te])[1]
            seed_probs.append(probs)
            metrics = classification_metrics(labels[te], probs, classes)
            results.append({'setting': 'video_aux', 'head': head, 'seed': seed, 'mean_video_gate': None,
                            **metrics})
            print(f'fold {args.fold} aux {head} seed {seed}: f1={metrics["macro_f1"]:.4f}', flush=True)
        preds = pd.DataFrame(np.mean(seed_probs, axis=0), columns=classes)
        preds.insert(0, 'label', df['label'].values[te])
        preds.insert(0, 'videoID', df['videoID'].values[te])
        aux_dir = os.path.join(args.save_dir, 'runs', f'aux_caption_{enc}', f'fold{args.fold}')
        os.makedirs(aux_dir, exist_ok=True)
        preds.to_csv(os.path.join(aux_dir, f'preds_video_aux_{head}.csv'), index=False)
    save_json(results, os.path.join(args.save_dir, 'runs', f'aux_caption_{enc}', f'fold{args.fold}', 'results.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict human caption embeddings from video (one fold)')
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--encoder', choices=['clip', 'mpnet'], default='clip')
    parser.add_argument('--video_run', default='video_clip_l14')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--inner_folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--temperature', type=float, default=0.07)
    parser.add_argument('--aux_weight', type=float, default=1.0)
    parser.add_argument('--n_seeds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
