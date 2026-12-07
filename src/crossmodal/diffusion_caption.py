"""
Diffusion-generated caption embeddings, adapted from PhenoSeq (github.com/reednaidoo/PhenoSeq).

A conditional DDPM learns p(caption embedding | video): T = 1000, cosine
schedule, sinusoidal timestep embedding fed to AdaLN in every block, conditioning by
cross-attention, targets standardised with training statistics, DDIM sampling (50 steps, eta 0)
with EMA weights, no classifier-free guidance. Adaptations to 1,250 training pairs: a smaller
denoiser (4 x 512), the pooled CLIP video vector as a single context token that is also added
to the AdaLN conditioning, and checkpoint selection on validation caption retrieval instead of
the noisy validation diffusion loss. The denoiser predicts the clean embedding x0 (as in the
DALL-E 2 prior) rather than PhenoSeq's noise eps: with eps-prediction, DDIM samples on this data
explode (standardised norm ~570 vs ~28 for real embeddings) and land off the caption manifold.

For one CV fold this
  1. trains the generator on the fold's training clips and draws K samples for every val/test
     clip (samples.npz);
  2. unless --no_crossfit, cross-fits generators on the training clips and writes the text run
     caption_diff_<enc> (protocol B, read by src/fusion/train_fusion.py): each training clip gets a
     sample from a generator that never saw it, val/test clips sample 0 of the full generator;
  3. reports generation quality (generation_quality.json): caption retrieval of one sample and of
     the K-sample mean, sample diversity, and a class probe trained on real caption embeddings.
"""
import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from data_loader.ucf_cap_cv import class_names, load_split
from src.crossmodal.predict_caption_embedding import retrieval, set_seed, write_text_run
from src.utils.metrics import save_json


# ----------------------------------------------------------------------------- diffusion

def cosine_alphas_cumprod(num_steps, s=0.008):
    steps = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    f = f / f[0]
    betas = (1 - f[1:] / f[:-1]).clamp(1e-5, 0.999)
    return torch.cumprod(1 - betas, dim=0).float()


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        self.register_buffer('freqs', torch.exp(-math.log(10000) * torch.arange(half) / half))

    def forward(self, t):
        args = t.float()[:, None] * self.freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class AdaLayerNorm(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * dim))

    def forward(self, x, cond):
        scale, shift = self.modulation(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class GEGLUFeedForward(nn.Module):
    def __init__(self, dim, mult, dropout):
        super().__init__()
        self.proj = nn.Linear(dim, 2 * dim * mult)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim * mult, dim))

    def forward(self, x):
        a, gate = self.proj(x).chunk(2, dim=-1)
        return self.out(a * F.gelu(gate))


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm_attn = AdaLayerNorm(dim, dim)
        self.norm_context = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = AdaLayerNorm(dim, dim)
        self.ff = GEGLUFeedForward(dim, 4, dropout)

    def forward(self, x, context, cond):
        context = self.norm_context(context)
        x = x + self.attn(self.norm_attn(x, cond), context, context, need_weights=False)[0]
        return x + self.ff(self.norm_ff(x, cond))


class Denoiser(nn.Module):
    """Predicts the noise added to a caption embedding, given the timestep and the video features."""

    def __init__(self, x_dim, video_dim, dim=512, layers=4, heads=8, time_dim=256, dropout=0.1):
        super().__init__()
        self.time = nn.Sequential(SinusoidalEmbedding(time_dim), nn.Linear(time_dim, dim), nn.Mish(),
                                  nn.Linear(dim, dim))
        self.video = nn.Sequential(nn.Linear(video_dim, dim), nn.Mish(), nn.LayerNorm(dim))
        self.x_in = nn.Sequential(nn.Linear(x_dim, dim), nn.Mish(), nn.LayerNorm(dim))
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, x_dim))
        nn.init.normal_(self.out[1].weight, std=1e-4)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x_t, t, video):
        context = self.video(video).unsqueeze(1)          # one context token
        cond = self.time(t) + context[:, 0]                # AdaLN conditioning: time + video
        h = self.x_in(x_t).unsqueeze(1)
        for block in self.blocks:
            h = block(h, context, cond)
        return self.out(h[:, 0])


class Diffusion:
    def __init__(self, num_steps=1000, prediction='x0'):
        self.num_steps = num_steps
        self.prediction = prediction          # 'x0' (DALL-E 2 prior) or 'eps' (PhenoSeq)
        self.alphas_cumprod = cosine_alphas_cumprod(num_steps)

    def loss(self, model, x0, video):
        t = torch.randint(0, self.num_steps, (len(x0),))
        noise = torch.randn_like(x0)
        a = self.alphas_cumprod[t][:, None]
        x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
        return F.mse_loss(model(x_t, t, video), x0 if self.prediction == 'x0' else noise)

    @torch.no_grad()
    def sample(self, model, video, steps=50, seed=0, batch_size=512):
        """Deterministic DDIM (eta = 0) from Gaussian noise drawn with the given seed."""
        model.eval()
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(len(video), model.out[1].out_features, generator=generator)
        timesteps = list(range(0, self.num_steps, self.num_steps // steps))[::-1]
        out = []
        for start in range(0, len(video), batch_size):
            xb, vb = x[start:start + batch_size], video[start:start + batch_size]
            for i, t in enumerate(timesteps):
                a = self.alphas_cumprod[t]
                a_prev = self.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps) else torch.tensor(1.0)
                out_t = model(xb, torch.full((len(xb),), t, dtype=torch.long), vb)
                if self.prediction == 'x0':
                    x0 = out_t
                    eps = (xb - a.sqrt() * x0) / (1 - a).sqrt()
                else:   # eps-prediction: x0 = (x_t - sqrt(1-a) eps) / sqrt(a) is unstable at small a
                    eps = out_t
                    x0 = (xb - (1 - a).sqrt() * eps) / a.sqrt()
                xb = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            out.append(xb)
        return torch.cat(out)


# ----------------------------------------------------------------------------- training

class Standardiser:
    def __init__(self, train):
        self.mean, self.std = train.mean(0), train.std(0) + 1e-6

    def __call__(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


def to_caption_space(samples, target_scaler):
    """Un-standardise generated samples and L2-normalise, like the real targets."""
    return F.normalize(torch.as_tensor(target_scaler.inverse(np.asarray(samples))), dim=-1).numpy()


def train_generator(video_tr, target_tr, video_va, target_va_unit, target_scaler, args, seed):
    """Train on standardised targets; keep the EMA weights with the best validation retrieval R@5."""
    set_seed(seed)
    diffusion = Diffusion(args.diffusion_steps, args.prediction)
    model = Denoiser(target_tr.shape[1], video_tr.shape[1], args.dim, args.layers)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, int(0.05 * args.steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * (
        0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warmup) / max(1, args.steps - warmup))))))
    video_tr, target_tr, video_va = (torch.tensor(a, dtype=torch.float) for a in (video_tr, target_tr, video_va))

    best, best_state, step, start = -1.0, None, 0, time.time()
    while step < args.steps:
        for idx in torch.randperm(len(target_tr)).split(args.batch_size):
            if len(idx) < args.batch_size // 2:
                continue
            model.train()
            loss = diffusion.loss(model, target_tr[idx], video_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                for p_ema, p in zip(ema.parameters(), model.parameters()):
                    p_ema.lerp_(p, 1 - args.ema_decay)
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                generated = to_caption_space(diffusion.sample(ema, video_va, args.sample_steps, seed=0),
                                             target_scaler)
                r5 = retrieval(generated, target_va_unit)['recall@5']
                print(f'  step {step}: loss={loss.item():.4f} val R@5={r5:.3f} '
                      f'({(time.time() - start) / 60:.1f} min)', flush=True)
                if r5 > best:
                    best, best_state = r5, copy.deepcopy(ema.state_dict())
            if step >= args.steps:
                break
    ema.load_state_dict(best_state)
    return ema, diffusion, best


def draw(model, diffusion, video, target_scaler, args, k_samples):
    video = torch.tensor(video, dtype=torch.float)
    return np.stack([to_caption_space(diffusion.sample(model, video, args.sample_steps, seed=k), target_scaler)
                     for k in range(k_samples)], axis=1)          # (n, K, dim), L2-normalised


def class_probe(targets, labels, tr, te, inputs):
    """Logistic regression trained on real training-caption embeddings, macro F1 on each test input."""
    probe = LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced').fit(targets[tr], labels[tr])
    return {name: float(f1_score(labels[te], probe.predict(x), average='macro')) for name, x in inputs.items()}


def main(args):
    torch.set_num_threads(args.threads)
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
    video_scaler, target_scaler = Standardiser(video['features'][tr]), Standardiser(targets[tr])
    v, y = video_scaler(video['features']), target_scaler(targets)
    out_dir = os.path.join(args.save_dir, 'runs', f'caption_diff_{args.encoder}', f'fold{args.fold}')
    os.makedirs(out_dir, exist_ok=True)

    held = va | te
    train_idx = np.flatnonzero(tr)
    inner = list(StratifiedGroupKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
                 .split(train_idx, labels[tr], df['source_video'].values[tr]))

    # 1. Generator on all training clips -> K samples for val and test clips
    if args.part in ('all', 'full'):
        print(f'fold {args.fold} [{args.encoder}] full generator', flush=True)
        model, diffusion, best_r5 = train_generator(v[tr], y[tr], v[va], targets[va], target_scaler, args,
                                                    args.seed)
        samples = draw(model, diffusion, v[held], target_scaler, args, args.k_samples)
        np.savez(os.path.join(out_dir, 'samples.npz'), videoID=df['videoID'].values[held],
                 split=df['split'].values[held], samples=samples.astype(np.float32), best_val_r5=best_r5)

    # 2. Cross-fitted generators (protocol B): one sample for each held-out training clip
    if args.part in ('all', 'inner') and not args.no_crossfit:
        for i in (range(args.inner_folds) if args.part == 'all' else [args.inner_index]):
            fit, out = inner[i]
            print(f'fold {args.fold} [{args.encoder}] cross-fit generator {i + 1}/{args.inner_folds}', flush=True)
            m, d, _ = train_generator(v[train_idx[fit]], y[train_idx[fit]], v[va], targets[va], target_scaler,
                                      args, args.seed + 1 + i)
            np.savez(os.path.join(out_dir, f'crossfit_{i}.npz'), videoID=df['videoID'].values[train_idx[out]],
                     emb=draw(m, d, v[train_idx[out]], target_scaler, args, 1)[:, 0].astype(np.float32))

    if args.part not in ('all', 'merge'):
        return

    # Merge: protocol B text run from the cross-fitted samples + sample 0 for val/test
    saved = np.load(os.path.join(out_dir, 'samples.npz'), allow_pickle=True)
    samples, best_r5 = saved['samples'], float(saved['best_val_r5'])
    if not args.no_crossfit:
        position = pd.Index(df['videoID'].values)
        generated = np.zeros_like(targets)
        generated[held] = samples[:, 0]
        for i in range(args.inner_folds):
            part = np.load(os.path.join(out_dir, f'crossfit_{i}.npz'), allow_pickle=True)
            generated[position.get_indexer(part['videoID'])] = part['emb']
        assert (np.linalg.norm(generated, axis=1) > 0).all(), 'missing generated embeddings'
        write_text_run(args.save_dir, f'caption_diff_{args.encoder}', args.fold, df, labels, classes, generated)

    # 3. Generation quality on the test fold
    test_samples = samples[te[held]]
    k = test_samples.shape[1]
    pairwise = np.einsum('nkd,njd->nkj', test_samples, test_samples)
    diversity = float((pairwise.sum((1, 2)) - k).mean() / (k * (k - 1)))
    sample_mean = F.normalize(torch.as_tensor(test_samples.mean(1)), dim=-1).numpy()
    probe_inputs = {'real': targets[te], 'diffusion_sample': test_samples[:, 0], 'diffusion_mean': sample_mean}
    regression = os.path.join(args.save_dir, 'runs', f'caption_pred_{args.encoder}', f'fold{args.fold}',
                              'embeddings.npz')
    if os.path.exists(regression):
        probe_inputs['regression'] = np.load(regression, allow_pickle=True)['emb_caption'][te]
    quality = {
        'best_val_recall@5': best_r5,
        'sample': retrieval(test_samples[:, 0], targets[te]),
        'sample_mean': retrieval(sample_mean, targets[te]),
        'mean_pairwise_cosine_between_samples': diversity,
        'class_probe_macro_f1': class_probe(targets, labels, tr, te, probe_inputs),
    }
    save_json(quality, os.path.join(out_dir, 'generation_quality.json'))
    print(f'fold {args.fold} [{args.encoder}] test R@5 sample={quality["sample"]["recall@5"]:.3f} '
          f'mean={quality["sample_mean"]["recall@5"]:.3f} diversity={diversity:.3f} '
          f'probe={quality["class_probe_macro_f1"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Diffusion-generated caption embeddings (one fold)')
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--encoder', choices=['clip', 'mpnet'], default='clip')
    parser.add_argument('--video_run', default='video_clip_l14')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--diffusion_steps', type=int, default=1000)
    parser.add_argument('--sample_steps', type=int, default=50)
    parser.add_argument('--prediction', choices=['x0', 'eps'], default='x0',
                        help='denoiser target; eps (PhenoSeq) gives exploding DDIM samples on this data')
    parser.add_argument('--k_samples', type=int, default=10)
    parser.add_argument('--dim', type=int, default=512)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=10000, help='optimiser steps per generator')
    parser.add_argument('--eval_every', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--inner_folds', type=int, default=5)
    parser.add_argument('--no_crossfit', action='store_true', help='skip protocol B (cross-fitted text run)')
    parser.add_argument('--part', choices=['all', 'full', 'inner', 'merge'], default='all',
                        help='run everything, or one piece so generators can train as parallel jobs')
    parser.add_argument('--inner_index', type=int, default=0, help='cross-fit generator to train with --part inner')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
