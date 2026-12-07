"""
Build leakage-free cross-validation splits for UCF-CAP.

The official UCF-CAP release has two problems for classification:
  * every clip in sents_val is also in sents_train;
  * test clips share source videos (e.g. Abuse042) with train clips.

Here every clip available on disk is pooled and assigned to one of K folds with
StratifiedGroupKFold, grouping by source video so that all clips cut from the
same UCF-Crime video land in the same fold. For fold k, fold k is the test set
and a grouped ~10% of the remaining clips is held out as validation.

Output: <save_dir>/UcfCap/splits/clips.csv with columns
    videoID, caption, video_path, label, source_video, fold, val_fold_<k>...
"""
import argparse
import glob
import os
import re

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def read_captions(captions_dir):
    captions = {}
    for split in ['train', 'val', 'test']:
        with open(os.path.join(captions_dir, f'sents_{split}_lc_nopunc.txt')) as f:
            for line in f:
                if line.strip():
                    vid, caption = line.rstrip('\n').split(' ', 1)
                    captions[vid] = ' '.join(caption.split())
    return captions


def read_mapping(captions_dir):
    mapping = {}
    with open(os.path.join(captions_dir, 'youtube_mapping.txt')) as f:
        for line in f:
            if line.strip():
                clip, vid = line.split()
                mapping[vid] = clip
    return mapping


def build_clip_table(data_dir, min_frames=8):
    captions_dir = os.path.join(data_dir, 'captions')
    clips_dir = os.path.join(data_dir, 'YouTubeClips')
    captions = read_captions(captions_dir)
    mapping = read_mapping(captions_dir)

    rows, missing = [], []
    for vid, clip in mapping.items():
        path = os.path.join(clips_dir, clip)
        n_frames = len(glob.glob(os.path.join(path, '*.jpg')))
        if n_frames < min_frames:
            missing.append(clip)
            continue
        rows.append({
            'videoID': vid,
            'caption': captions[vid],
            'video_path': path,
            'label': re.match(r'[A-Za-z]+', clip).group(),
            'source_video': re.sub(r'_x264_\d+$', '', clip),
            'num_frames': n_frames,
        })
    return pd.DataFrame(rows), missing


def assign_folds(df, n_folds, n_val_splits, seed):
    df = df.copy()
    df['fold'] = -1
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(outer.split(df, df['label'], df['source_video'])):
        df.loc[df.index[test_idx], 'fold'] = k

    # For each test fold, carve a grouped validation set out of the remaining folds
    for k in range(n_folds):
        col = f'val_fold_{k}'
        df[col] = False
        rest = df[df['fold'] != k]
        inner = StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=seed + k)
        _, val_idx = next(inner.split(rest, rest['label'], rest['source_video']))
        df.loc[rest.index[val_idx], col] = True
    return df


def check_no_leakage(df, n_folds):
    for k in range(n_folds):
        test = set(df.loc[df['fold'] == k, 'source_video'])
        val = set(df.loc[df[f'val_fold_{k}'], 'source_video'])
        train = set(df.loc[(df['fold'] != k) & ~df[f'val_fold_{k}'], 'source_video'])
        assert not (train & test) and not (train & val) and not (val & test), f'leakage in fold {k}'


def main(args):
    data_dir = os.path.join(args.save_dir, 'UcfCap')
    df, missing = build_clip_table(data_dir)
    df = assign_folds(df, args.n_folds, args.n_val_splits, args.seed)
    check_no_leakage(df, args.n_folds)

    out_dir = os.path.join(data_dir, 'splits')
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'clips.csv'), index=False)

    print(f'Clips on disk: {len(df)} | skipped (no frames): {len(missing)}')
    print(f'Source videos: {df["source_video"].nunique()} | classes: {df["label"].nunique()}')
    for k in range(args.n_folds):
        n_test = (df['fold'] == k).sum()
        n_val = df[f'val_fold_{k}'].sum()
        print(f'fold {k}: train={len(df) - n_test - n_val} val={n_val} test={n_test}')
    print(pd.crosstab(df['label'], df['fold']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build grouped CV splits for UCF-CAP')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--n_val_splits', type=int, default=8, help='val is 1/n of the non-test clips')
    parser.add_argument('--seed', type=int, default=42)
    main(parser.parse_args())
