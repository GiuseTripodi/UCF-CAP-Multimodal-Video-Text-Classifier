"""
Temporal transformer on frozen per-frame CLIP embeddings, for one CV fold (CLIP4Clip "seqTransf").

Input: frame embeddings from src/unimodal/extract_frame_embeddings.py. Each clip is represented by
--num_frames frames, one per equal-length segment (random position inside each segment while training,
as augmentation; segment centre at validation/test). Learnable positional embeddings give the model the
frame order that mean/max pooling discards:

    h = x + Transformer(x + pos),   z = mean_t h_t,   logits = W z

The epoch with the best validation macro-F1 is kept, and the pooled vector z of every clip is exported as
<save_dir>/runs/<name>/fold<k>/embeddings.npz (key emb_caption), the format read by
src/fusion/train_fusion.py, as for the fine-tuned text encoder.

Usage: python src/unimodal/train_temporal.py --fold 0 [--name video_clip_temporal]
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
from data_loader.ucf_cap_cv import load_split, segment_indices
from scripts.build_temporal_variants import load_frames
from src.utils.metrics import classification_metrics, save_json


class SeqTransf(nn.Module):
    def __init__(self, dim, num_frames, num_classes, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, num_frames, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(dim, num_classes)

    def embed(self, x):
        return (x + self.encoder(x + self.pos)).mean(dim=1)

    def forward(self, x):
        return self.classifier(self.dropout(self.embed(x)))


def sample(seqs, num_frames, train):
    return torch.tensor(np.stack([s[segment_indices(len(s), num_frames, random_offset=train)] for s in seqs]))


@torch.no_grad()
def run(model, seqs, num_frames, batch_size=64, embed=False):
    model.eval()
    x = sample(seqs, num_frames, train=False)
    out = [model.embed(b) if embed else torch.softmax(model(b), dim=1) for b in x.split(batch_size)]
    return torch.cat(out).numpy()


def main(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    clips_csv = os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv')
    clips = pd.read_csv(clips_csv)
    classes = sorted(clips['label'].unique())
    labels = clips['label'].map({c: i for i, c in enumerate(classes)}).values
    ids, seqs = load_frames(args.save_dir, args.frames_run)
    assert (ids == clips['videoID'].values).all()
    split = load_split(clips_csv, args.fold, 'all')['split'].values
    idx = {s: np.where(split == s)[0] for s in ('train', 'val', 'test')}
    part = {s: [seqs[i] for i in idx[s]] for s in idx}
    y = {s: labels[idx[s]] for s in idx}

    model = SeqTransf(seqs[0].shape[1], args.num_frames, len(classes), args.layers, args.heads, args.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = torch.tensor(len(y['train']) / (len(classes) * np.bincount(y['train'], minlength=len(classes))),
                           dtype=torch.float)
    criterion = nn.CrossEntropyLoss(weight=weights)
    y_tr = torch.tensor(y['train'])

    best_f1, best_state, patience = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        x_tr = sample(part['train'], args.num_frames, train=True)  # new frame positions every epoch
        for b in torch.randperm(len(y_tr)).split(args.batch_size):
            loss = criterion(model(x_tr[b]), y_tr[b])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        val_f1 = classification_metrics(y['val'], run(model, part['val'], args.num_frames),
                                        list(range(len(classes))))['macro_f1']
        print(f'fold {args.fold} epoch {epoch:3d} loss {loss.item():.3f} val_f1 {val_f1:.4f}', flush=True)
        if val_f1 > best_f1:
            best_f1, best_state, patience = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= args.patience:
                break
    model.load_state_dict(best_state)

    out_dir = os.path.join(args.save_dir, 'runs', args.name, f'fold{args.fold}')
    os.makedirs(out_dir, exist_ok=True)
    metrics = classification_metrics(y['test'], run(model, part['test'], args.num_frames), classes)
    save_json({'val_macro_f1': best_f1, **metrics}, os.path.join(out_dir, 'metrics_test_temporal.json'))
    print(f'fold {args.fold} | best val f1 {best_f1:.4f} | test acc {metrics["accuracy"]:.4f} '
          f'f1 {metrics["macro_f1"]:.4f}')
    np.savez(os.path.join(out_dir, 'embeddings.npz'), classes=np.array(classes), videoID=clips['videoID'].values,
             split=split, label=labels, emb_caption=run(model, seqs, args.num_frames, embed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Temporal transformer on frozen CLIP frame embeddings')
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--name', default='video_clip_temporal')
    parser.add_argument('--frames_run', default='clip_frames_l14')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--num_frames', type=int, default=32)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=8)
    main(parser.parse_args())
