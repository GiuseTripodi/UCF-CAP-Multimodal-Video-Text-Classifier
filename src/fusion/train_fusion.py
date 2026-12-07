"""
Stage 2: train fusion heads on frozen stage-1 embeddings for one CV fold.

Heads: video-only, text-only, concat, add, gated (learned per-dimension weight
between modalities). Each head is trained under up to three caption settings:

  human            human captions at train and test time (upper bound)
  human_to_gen     trained on human captions, tested on generated captions
  generated        generated captions at train and test time (deployable)

Results go to <save_dir>/runs/<name>/fold<k>/results.json.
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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.utils.metrics import classification_metrics, save_json

HEADS = ['video', 'text', 'concat', 'add', 'gated']


class FusionHead(nn.Module):
    def __init__(self, video_dim, text_dim, num_classes, fusion, proj_dim=256, modality_dropout=0.2):
        super().__init__()
        self.fusion = fusion
        self.modality_dropout = modality_dropout
        self.proj_video = nn.Linear(video_dim, proj_dim)
        self.proj_text = nn.Sequential(nn.Linear(text_dim, proj_dim), nn.ReLU())
        if fusion == 'gated':
            self.gate = nn.Linear(2 * proj_dim, proj_dim)
        in_dim = 2 * proj_dim if fusion == 'concat' else proj_dim
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        self.last_gate = None

    def forward(self, video, text):
        if self.training and self.fusion in ('concat', 'add', 'gated') and self.modality_dropout > 0:
            # Drop at most one modality per sample so the head cannot ignore the weaker one
            drop = torch.rand(video.size(0), device=video.device)
            video = video * (drop >= self.modality_dropout / 2).float().unsqueeze(1)
            text = text * ((drop < self.modality_dropout / 2) | (drop >= self.modality_dropout)).float().unsqueeze(1)

        h_video, h_text = self.proj_video(video), self.proj_text(text)
        if self.fusion == 'video':
            z = h_video
        elif self.fusion == 'text':
            z = h_text
        elif self.fusion == 'concat':
            z = torch.cat([h_video, h_text], dim=1)
        elif self.fusion == 'add':
            z = h_video + h_text
        else:
            g = torch.sigmoid(self.gate(torch.cat([h_video, h_text], dim=1)))
            self.last_gate = g.detach()
            z = g * h_video + (1 - g) * h_text
        return self.classifier(z)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def standardise(train, *others):
    mean, std = train.mean(0, keepdims=True), train.std(0, keepdims=True) + 1e-6
    return [(x - mean) / std for x in (train, *others)]


def predict_head(model, v, t):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.as_tensor(v, dtype=torch.float), torch.as_tensor(t, dtype=torch.float)),
                             dim=1).numpy()


def train_head(fusion, train, val, num_classes, args, seed):
    """Train one head on (video, text, labels) arrays; select the epoch with best val macro F1."""
    set_seed(seed)
    (v_tr, t_tr, y_tr), (v_va, t_va, y_va) = train, val
    model = FusionHead(v_tr.shape[1], t_tr.shape[1], num_classes, fusion,
                       modality_dropout=args.modality_dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = torch.tensor(len(y_tr) / (num_classes * np.bincount(y_tr, minlength=num_classes)),
                           dtype=torch.float)
    criterion = nn.CrossEntropyLoss(weight=weights)
    v_tr, t_tr, v_va, t_va = (torch.tensor(a, dtype=torch.float) for a in (v_tr, t_tr, v_va, t_va))
    y_tr_t = torch.tensor(y_tr)

    best_f1, best_state, patience = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        for idx in torch.randperm(len(y_tr)).split(args.batch_size):
            loss = criterion(model(v_tr[idx], t_tr[idx]), y_tr_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_f1 = classification_metrics(y_va, predict_head(model, v_va, t_va),
                                        list(range(num_classes)))['macro_f1']
        if val_f1 > best_f1:
            best_f1, best_state, patience = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= args.patience:
                break

    model.load_state_dict(best_state)
    return model, best_f1


def fit_head(fusion, data, num_classes, args, seed):
    train, val, (v_te, t_te, _) = data
    model, best_f1 = train_head(fusion, train, val, num_classes, args, seed)
    probs_val = predict_head(model, val[0], val[1])  # calibration set for conformal prediction
    probs = predict_head(model, v_te, t_te)
    gate = float(model.last_gate.mean()) if fusion == 'gated' else None
    return probs, best_f1, gate, probs_val


def load_embeddings(save_dir, run, fold):
    data = np.load(os.path.join(save_dir, 'runs', run, f'fold{fold}', 'embeddings.npz'), allow_pickle=True)
    order = np.argsort(data['videoID'])
    return {k: data[k][order] for k in data.files if k != 'classes'}, list(data['classes'])


def main(args):
    video, classes = load_embeddings(args.save_dir, args.video_run, args.fold)
    text, _ = load_embeddings(args.save_dir, args.text_run, args.fold)
    assert (video['videoID'] == text['videoID']).all(), 'video and text runs cover different clips'
    split, labels = video['split'], video['label'].astype(int)

    # Text embeddings used for (train/val, test) under each caption setting
    settings = {'human': (text['emb_caption'], text['emb_caption'])}
    if 'emb_generated_caption' in text:
        settings['human_to_gen'] = (text['emb_caption'], text['emb_generated_caption'])
    if args.text_run_generated:
        text_gen, _ = load_embeddings(args.save_dir, args.text_run_generated, args.fold)
        assert (text_gen['videoID'] == video['videoID']).all()
        settings['generated'] = (text_gen['emb_generated_caption'], text_gen['emb_generated_caption'])

    masks = [split == s for s in ('train', 'val', 'test')]
    out_dir = os.path.join(args.save_dir, 'runs', args.name, f'fold{args.fold}')
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for setting, (text_fit, text_test) in settings.items():
        v_tr, v_va, v_te = standardise(*(video['emb_caption'][m] for m in masks))
        t_tr, t_va, t_te = standardise(text_fit[masks[0]], text_fit[masks[1]], text_test[masks[2]])
        data = [(v_tr, t_tr, labels[masks[0]]), (v_va, t_va, labels[masks[1]]), (v_te, t_te, labels[masks[2]])]
        for head in HEADS:
            if head == 'video' and setting != 'human':
                continue  # video-only does not depend on captions
            seed_probs, seed_probs_val = [], []
            for seed in range(args.n_seeds):
                probs, val_f1, gate, probs_val = fit_head(head, data, len(classes), args, seed)
                seed_probs.append(probs)
                seed_probs_val.append(probs_val)
                metrics = classification_metrics(labels[masks[2]], probs, classes)
                results.append({'setting': setting, 'head': head, 'seed': seed, 'val_macro_f1': val_f1,
                                'mean_video_gate': gate, **metrics})
                print(f'fold {args.fold} | {setting:12s} | {head:6s} | seed {seed} | '
                      f'acc={metrics["accuracy"]:.4f} f1={metrics["macro_f1"]:.4f}'
                      + (f' gate={gate:.3f}' if gate is not None else ''), flush=True)

            # Per-clip test probabilities averaged over seeds, for paired significance tests
            preds = pd.DataFrame(np.mean(seed_probs, axis=0), columns=classes)
            preds.insert(0, 'label', [classes[i] for i in labels[masks[2]]])
            preds.insert(0, 'videoID', video['videoID'][masks[2]])
            preds.to_csv(os.path.join(out_dir, f'preds_{setting}_{head}.csv'), index=False)

            if args.save_uq:
                # Uncertainty analysis: val probabilities (conformal calibration) and per-seed test probabilities
                val = pd.DataFrame(np.mean(seed_probs_val, axis=0), columns=classes)
                val.insert(0, 'label', [classes[i] for i in labels[masks[1]]])
                val.insert(0, 'videoID', video['videoID'][masks[1]])
                val.to_csv(os.path.join(out_dir, f'preds_{setting}_{head}_val.csv'), index=False)
                np.savez(os.path.join(out_dir, f'probs_{setting}_{head}_seeds.npz'),
                         test=np.stack(seed_probs), val=np.stack(seed_probs_val),
                         videoID_test=video['videoID'][masks[2]], videoID_val=video['videoID'][masks[1]])

    save_json(results, os.path.join(out_dir, 'results.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 2: fusion heads on frozen embeddings')
    parser.add_argument('--name', default='fusion')
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--video_run', default='video_timesformer')
    parser.add_argument('--text_run', default='text_distilbert_human')
    parser.add_argument('--text_run_generated', default='',
                        help='Text run trained on generated captions (enables the "generated" setting)')
    parser.add_argument('--n_seeds', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--modality_dropout', type=float, default=0.2)
    parser.add_argument('--save_uq', action='store_true',
                        help='Also save val probabilities and per-seed probabilities (uncertainty analysis)')
    main(parser.parse_args())
