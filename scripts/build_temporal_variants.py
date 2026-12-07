"""
Build fixed-vector video runs from dense per-frame CLIP embeddings (src/unimodal/extract_frame_embeddings.py).

Variants (each written as <save_dir>/runs/<name>/fold<k>/embeddings.npz, the format read by
src/fusion/train_fusion.py):
  video_clip_dense32      32 segment-centre frames, mean + max (sanity check: reproduces video_clip_l14)
  video_clip_all          all frames, mean + max
  video_clip_all_motion   all frames, mean + max + std over time + mean |f_{t+1} - f_t| (motion)

Usage: python scripts/build_temporal_variants.py [--save_dir data] [--frames_run clip_frames_l14]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader.ucf_cap_cv import load_split, segment_indices


def load_frames(save_dir, run):
    data = np.load(os.path.join(save_dir, 'runs', run, 'frames.npz'), allow_pickle=True)
    feats, offsets = data['features'], data['offsets']
    return data['videoID'], [feats[offsets[c]:offsets[c + 1]].astype(np.float32) for c in range(len(offsets) - 1)]


def mean_max(f):
    return np.concatenate([f.mean(0), f.max(0)])


def variants(seq):
    dense32 = seq[segment_indices(len(seq), 32, random_offset=False)]
    motion = np.abs(np.diff(seq, axis=0)).mean(0)
    return {'video_clip_dense32': mean_max(dense32),
            'video_clip_all': mean_max(seq),
            'video_clip_all_motion': np.concatenate([mean_max(seq), seq.std(0), motion])}


def write_run(save_dir, name, clips_csv, clips, features):
    classes = sorted(clips['label'].unique())
    labels = clips['label'].map({c: i for i, c in enumerate(classes)}).values
    out_dir = os.path.join(save_dir, 'runs', name)
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, 'features.npz'), videoID=clips['videoID'].values, label=labels,
             features=features, classes=np.array(classes))
    for k in sorted(clips['fold'].unique()):
        split = load_split(clips_csv, k, 'all')['split'].values  # same row order as clips.csv
        os.makedirs(os.path.join(out_dir, f'fold{k}'), exist_ok=True)
        np.savez(os.path.join(out_dir, f'fold{k}', 'embeddings.npz'), classes=np.array(classes),
                 videoID=clips['videoID'].values, split=split, label=labels, emb_caption=features)
    print(f'{name}: {features.shape}')


def main(args):
    clips_csv = os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv')
    clips = pd.read_csv(clips_csv)
    ids, seqs = load_frames(args.save_dir, args.frames_run)
    assert (ids == clips['videoID'].values).all(), 'frame embeddings not in clips.csv order'

    built = [variants(s) for s in seqs]
    out = {name: np.stack([b[name] for b in built]) for name in built[0]}
    for name, features in out.items():
        write_run(args.save_dir, name, clips_csv, clips, features)

    # Sanity check against the original pooled CLIP features
    ref_path = os.path.join(args.save_dir, 'runs', 'video_clip_l14', 'features.npz')
    if os.path.exists(ref_path):
        ref = np.load(ref_path, allow_pickle=True)['features']
        a, b = out['video_clip_dense32'], ref
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        print(f'dense32 vs video_clip_l14: cosine min {cos.min():.4f}, mean {cos.mean():.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build temporal video variants from frame embeddings')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    parser.add_argument('--frames_run', default='clip_frames_l14')
    main(parser.parse_args())
