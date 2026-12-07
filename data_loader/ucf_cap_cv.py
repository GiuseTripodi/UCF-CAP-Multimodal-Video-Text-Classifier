import glob
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2


def load_split(clips_csv, fold, split, captions_csv=None):
    """
    Return the rows of clips.csv belonging to one split of one CV fold.

    Args:
        clips_csv: Path to splits/clips.csv produced by scripts/make_splits.py
        fold: Test fold index
        split: 'train', 'val', 'test' or 'all'
        captions_csv: Optional CSV (videoID, generated_caption) merged in as a column
    """
    df = pd.read_csv(clips_csv)
    if captions_csv is not None:
        generated = pd.read_csv(captions_csv)[['videoID', 'generated_caption']]
        df = df.merge(generated, on='videoID', how='left')

    is_test = df['fold'] == fold
    is_val = df[f'val_fold_{fold}']
    df['split'] = np.where(is_test, 'test', np.where(is_val, 'val', 'train'))
    if split != 'all':
        df = df[df['split'] == split]
    return df.reset_index(drop=True)


def class_names(clips_csv):
    return sorted(pd.read_csv(clips_csv)['label'].unique())


def segment_indices(total_frames, num_frames, random_offset, offset=0.5):
    """
    TSN-style sampling: one frame per equal-length segment.
    Random position in train; at eval, `offset` in [0, 1) picks the position
    inside each segment (0.5 = centre), which gives distinct test-time crops.
    """
    edges = np.linspace(0, total_frames, num_frames + 1)
    if random_offset:
        idx = edges[:-1] + np.random.rand(num_frames) * (edges[1:] - edges[:-1])
    else:
        idx = edges[:-1] + offset * (edges[1:] - edges[:-1])
    return np.clip(idx.astype(int), 0, total_frames - 1)


class UcfCapClips(Dataset):
    """
    UCF-CAP clips for one CV split. Returns (video, caption, label_idx, videoID).
    """

    def __init__(self, df, classes, num_frames=16, img_size=224, train=False,
                 mean=(0.45, 0.45, 0.45), std=(0.225, 0.225, 0.225),
                 caption_column='caption', load_video=True):
        self.df = df
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.num_frames = num_frames
        self.train = train
        self.caption_column = caption_column
        self.load_video = load_video
        self.offset = 0.5  # eval-time position inside each segment, see segment_indices

        # v2 transforms share random parameters across the leading (time) dimension
        if train:
            self.transform = v2.Compose([
                v2.RandomResizedCrop(img_size, scale=(0.6, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=mean, std=std),
            ])
        else:
            self.transform = v2.Compose([
                v2.Resize((img_size, img_size), antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=mean, std=std),
            ])

    def __len__(self):
        return len(self.df)

    def _load_frames(self, path):
        frame_paths = sorted(glob.glob(os.path.join(path, '*.jpg')))
        indices = segment_indices(len(frame_paths), self.num_frames, random_offset=self.train,
                                  offset=self.offset)
        frames = [torch.from_numpy(np.array(Image.open(frame_paths[i]).convert('RGB')))
                  for i in indices]
        video = torch.stack(frames).permute(0, 3, 1, 2)  # (T, 3, H, W) uint8
        return self.transform(video)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video = self._load_frames(row['video_path']) if self.load_video else torch.empty(0)
        caption = row[self.caption_column]
        if not isinstance(caption, str):
            caption = ''
        return video, caption, self.class_to_idx[row['label']], row['videoID']


def collate_clips(batch):
    videos = torch.stack([item[0] for item in batch])
    captions = [item[1] for item in batch]
    labels = torch.tensor([item[2] for item in batch], dtype=torch.long)
    video_ids = [item[3] for item in batch]
    return videos, captions, labels, video_ids
