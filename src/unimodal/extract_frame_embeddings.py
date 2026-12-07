"""
Extract frozen CLIP embeddings for EVERY frame of every UCF-CAP clip.

Unlike extract_frozen.py, which keeps only a pooled vector per clip, this keeps the per-frame sequence so
that temporal variants (all frames, motion statistics, a temporal transformer) can be built offline
without re-running CLIP. Frames are preprocessed exactly as in extract_frozen.py (HF image processor) and
L2-normalised, so pooling 32 segment-centre frames reproduces the video_clip_l14 features.

Output: <save_dir>/runs/<name>/frames.npz with
  videoID  (C,)       clip ids in clips.csv order
  offsets  (C+1,)     clip c owns rows offsets[c]:offsets[c+1]
  features (N, D)     float16, L2-normalised frame embeddings in temporal order

Usage: python src/unimodal/extract_frame_embeddings.py --model_path <clip dir> --name clip_frames_l14
CPU, sharded: run with --shard k --num_shards n for k = 0..n-1 (each writes frames_shard<k>.npz for a
contiguous block of clips), then once with --merge --num_shards n to write frames.npz.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from data_loader.ucf_cap_cv import segment_indices
from src.unimodal.extract_frozen import device, full_frame, load_backbone


class AllFrames(Dataset):
    """Preprocessed pixel values of every frame of one clip, (T, 3, 224, 224) float16."""

    def __init__(self, paths, processor, num_frames=0):
        self.paths, self.processor, self.num_frames = paths, processor, num_frames

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        frame_paths = sorted(glob.glob(os.path.join(self.paths[idx], '*.jpg')))
        if self.num_frames:  # segment-centre frames only, as in extract_frozen.py
            frame_paths = [frame_paths[i] for i in segment_indices(len(frame_paths), self.num_frames, random_offset=False)]
        frames = [Image.open(p).convert('RGB') for p in frame_paths]
        return self.processor(images=frames, return_tensors='pt')['pixel_values'].half()


@torch.no_grad()
def embed_frames(model, pixels, chunk):
    out = []
    for part in pixels.split(chunk):
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            feats = model.get_image_features(pixel_values=part.to(device).float()).float()
        out.append(torch.nn.functional.normalize(feats, dim=-1).half().cpu())
    return torch.cat(out)


def shard_path(out_dir, k):
    return os.path.join(out_dir, f'frames_shard{k:03d}.npz')


def merge(clips, out_dir, num_shards):
    parts = [np.load(shard_path(out_dir, k), allow_pickle=True) for k in range(num_shards)]
    ids = np.concatenate([p['videoID'] for p in parts])
    assert (ids == clips['videoID'].values).all(), 'shards do not cover clips.csv in order'
    lengths = np.concatenate([p['lengths'] for p in parts])
    return np.concatenate([p['features'] for p in parts]), np.concatenate([[0], np.cumsum(lengths)])


def main(args):
    clips = pd.read_csv(os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv'))
    out_dir = os.path.join(args.save_dir, 'runs', args.name)
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(args.threads)

    if args.merge:
        features, offsets = merge(clips, out_dir, args.num_shards)
    else:
        rows = np.array_split(np.arange(len(clips)), args.num_shards)[args.shard]
        part = clips.iloc[rows]
        model, processor = load_backbone('clip', args.model_path)
        if args.no_crop:
            processor = full_frame(processor)
        loader = DataLoader(AllFrames(part['video_path'].tolist(), processor, args.num_frames), batch_size=None,
                            num_workers=args.num_workers, prefetch_factor=2)
        features, lengths = [], []
        for pixels in tqdm(loader, total=len(part), mininterval=60):
            feats = embed_frames(model, pixels, args.chunk)
            features.append(feats.numpy())
            lengths.append(len(feats))
        features = np.concatenate(features)
        if args.num_shards > 1:
            np.savez(shard_path(out_dir, args.shard), videoID=part['videoID'].values,
                     lengths=np.asarray(lengths), features=features)
            print(f'Shard {args.shard}: frames {features.shape}, clips {len(part)}')
            return
        offsets = np.concatenate([[0], np.cumsum(lengths)])
    print(f'Frames: {features.shape}, clips: {len(clips)}')
    np.savez(os.path.join(out_dir, 'frames.npz'), videoID=clips['videoID'].values,
             offsets=np.asarray(offsets), features=features)
    print(f'Saved to {out_dir}/frames.npz')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract frozen CLIP embeddings for every frame')
    parser.add_argument('--model_path', default='')
    parser.add_argument('--name', default='clip_frames_l14')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--chunk', type=int, default=256, help='Frames per forward pass')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--num_frames', type=int, default=0, help='0 = every frame; N = N segment-centre frames')
    parser.add_argument('--no_crop', action='store_true', help='Whole frame squashed to 224x224, no centre crop')
    parser.add_argument('--merge', action='store_true', help='Combine the shard files into frames.npz')
    main(parser.parse_args())
