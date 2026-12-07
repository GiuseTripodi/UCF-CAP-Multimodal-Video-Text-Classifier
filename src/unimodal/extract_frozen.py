"""
Extract frozen video features (no fine-tuning) for every UCF-CAP clip.

Backbones:
  clip / siglip  image encoders applied per frame; the per-frame embeddings are
                 pooled over time with mean and max (max keeps short events
                 such as a shot or a punch from being averaged away)
  videomae       video encoder on 16-frame inputs, mean-pooled tokens

`--test_clips` averages the clip embedding over several temporal crops.
Features are written once and then re-packaged per CV fold as
<save_dir>/runs/<name>/fold<k>/embeddings.npz, the format stage 2
(src/fusion/train_fusion.py) reads.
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
from transformers import AutoImageProcessor, AutoModel, CLIPModel, SiglipModel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from data_loader.ucf_cap_cv import load_split, segment_indices

device = 'cuda' if torch.cuda.is_available() else 'cpu'


class ClipFrames(Dataset):
    """Raw RGB frames of one temporal crop per clip, shape (T, H, W, 3)."""

    def __init__(self, paths, num_frames, offset):
        self.paths, self.num_frames, self.offset = paths, num_frames, offset

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        frame_paths = sorted(glob.glob(os.path.join(self.paths[idx], '*.jpg')))
        indices = segment_indices(len(frame_paths), self.num_frames, random_offset=False, offset=self.offset)
        return np.stack([np.array(Image.open(frame_paths[i]).convert('RGB')) for i in indices])


def load_backbone(kind, model_path):
    processor = AutoImageProcessor.from_pretrained(model_path)
    if kind == 'clip':
        model = CLIPModel.from_pretrained(model_path)
    elif kind == 'siglip':
        model = SiglipModel.from_pretrained(model_path)
    else:
        model = AutoModel.from_pretrained(model_path)
    return model.to(device).eval(), processor


def full_frame(processor, side=224):
    """Squash the whole frame to side x side instead of resize-short-side + centre crop, which drops
    the left/right quarter of a 320x240 frame."""
    processor.do_center_crop = False
    processor.size = {'height': side, 'width': side}
    return processor


@torch.no_grad()
def embed_batch(kind, model, processor, videos):
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        if kind == 'videomae':
            # The VideoMAE processor expects each video as a list of (H, W, 3) frames
            pixels = processor([list(v) for v in videos], return_tensors='pt')['pixel_values'].to(device)
            return model(pixel_values=pixels).last_hidden_state.mean(dim=1).float()

        # Image encoders: embed every frame, then pool over time
        num_frames = videos[0].shape[0]
        frames = [Image.fromarray(f) for v in videos for f in v]
        pixels = processor(images=frames, return_tensors='pt')['pixel_values'].to(device)
        feats = model.get_image_features(pixel_values=pixels).float()
        feats = torch.nn.functional.normalize(feats, dim=-1).view(len(videos), num_frames, -1)
        return torch.cat([feats.mean(dim=1), feats.max(dim=1).values], dim=1)


def main(args):
    clips_csv = os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv')
    clips = pd.read_csv(clips_csv)
    classes = sorted(clips['label'].unique())
    out_dir = os.path.join(args.save_dir, 'runs', args.name)
    os.makedirs(out_dir, exist_ok=True)

    model, processor = load_backbone(args.backbone, args.model_path)
    if args.no_crop:
        processor = full_frame(processor)
    crops = []
    for offset in (np.arange(args.test_clips) + 0.5) / args.test_clips:
        loader = DataLoader(ClipFrames(clips['video_path'].tolist(), args.num_frames, offset),
                            batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=list)
        crops.append(torch.cat([embed_batch(args.backbone, model, processor, videos).cpu()
                                for videos in tqdm(loader, desc=f'offset {offset:.2f}')]).numpy())
    features = np.mean(crops, axis=0)
    print(f'Features: {features.shape}')

    labels = clips['label'].map({c: i for i, c in enumerate(classes)}).values
    np.savez(os.path.join(out_dir, 'features.npz'), videoID=clips['videoID'].values, label=labels,
             features=features, classes=np.array(classes))

    for k in sorted(clips['fold'].unique()):
        split = load_split(clips_csv, k, 'all')['split'].values  # same row order as clips.csv
        fold_dir = os.path.join(out_dir, f'fold{k}')
        os.makedirs(fold_dir, exist_ok=True)
        np.savez(os.path.join(fold_dir, 'embeddings.npz'), classes=np.array(classes),
                 videoID=clips['videoID'].values, split=split, label=labels, emb_caption=features)
    print(f'Saved per-fold embeddings to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract frozen video features for all clips')
    parser.add_argument('--backbone', choices=['clip', 'siglip', 'videomae'], required=True)
    parser.add_argument('--model_path', required=True, help='HF id or local directory')
    parser.add_argument('--name', required=True, help='Results go to <save_dir>/runs/<name>')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--num_frames', type=int, default=32)
    parser.add_argument('--test_clips', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--no_crop', action='store_true', help='Whole frame squashed to 224x224, no centre crop')
    main(parser.parse_args())
