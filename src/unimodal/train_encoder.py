"""
Stage 1: fine-tune a single-modality encoder (video or text) on one CV fold.

For the fold it
  * trains the encoder + linear head, selecting the epoch with best val macro F1,
  * evaluates on the test fold (metrics_test*.json, preds_test*.csv),
  * exports pooled embeddings for every clip of the fold (embeddings.npz),
    which stage 2 (src/fusion/train_fusion.py) consumes.
"""
import argparse
import copy
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.utils import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoImageProcessor, AutoModel, AutoTokenizer,
                          get_cosine_schedule_with_warmup)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from data_loader.ucf_cap_cv import UcfCapClips, class_names, collate_clips, load_split
from src.utils.metrics import classification_metrics, save_json

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VideoEncoder(nn.Module):
    """HF video transformer with only the last `trainable_layers` blocks unfrozen."""

    def __init__(self, model_name, num_classes, trainable_layers=4):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.pooling = 'mean' if self.backbone.config.model_type == 'videomae' else 'cls'
        hidden = self.backbone.config.hidden_size

        for param in self.backbone.parameters():
            param.requires_grad = False
        if trainable_layers > 0:
            for layer in self.backbone.encoder.layer[-trainable_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
        for name in ('layernorm', 'fc_norm'):
            module = getattr(self.backbone, name, None)
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = True

        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def embed(self, videos, captions=None):
        hidden = self.backbone(pixel_values=videos).last_hidden_state
        return hidden.mean(dim=1) if self.pooling == 'mean' else hidden[:, 0]

    def forward(self, videos, captions=None):
        return self.head(self.embed(videos))


class TextEncoder(nn.Module):
    """HF text transformer, fully fine-tuned, [CLS] or mean pooling."""

    def __init__(self, model_name, num_classes, max_length=32, pooling='cls'):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name)
        self.max_length = max_length
        self.pooling = pooling
        self.head = nn.Sequential(nn.Dropout(0.3),
                                  nn.Linear(self.backbone.config.hidden_size, num_classes))

    def embed(self, videos, captions):
        encoded = self.tokenizer(captions, padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors='pt').to(device)
        hidden = self.backbone(**encoded).last_hidden_state
        if self.pooling == 'cls':
            return hidden[:, 0]
        # Mean over real tokens, as sentence-transformers models are trained
        mask = encoded['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

    def forward(self, videos, captions):
        return self.head(self.embed(videos, captions))


def make_loader(df, classes, args, train, caption_column, image_stats):
    dataset = UcfCapClips(df, classes, num_frames=args.num_frames, img_size=args.img_size,
                          train=train, mean=image_stats[0], std=image_stats[1],
                          caption_column=caption_column, load_video=args.modality == 'video')
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=train,
                      num_workers=args.num_workers, collate_fn=collate_clips,
                      pin_memory=device == 'cuda', drop_last=train and len(dataset) > args.batch_size)


@torch.no_grad()
def run_inference(model, loader, test_clips=1):
    """Predict every clip; with test_clips > 1, average over temporal crops at different offsets."""
    model.eval()
    all_probs, all_embs = [], []
    for offset in (np.arange(test_clips) + 0.5) / test_clips:
        loader.dataset.offset = offset
        ids, labels, probs, embs = [], [], [], []
        for videos, captions, y, video_ids in tqdm(loader, desc='Inference', leave=False):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                emb = model.embed(videos.to(device, non_blocking=True), captions)
                logits = model.head(emb)
            probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            embs.append(emb.float().cpu().numpy())
            labels.extend(y.tolist())
            ids.extend(video_ids)
        all_probs.append(np.concatenate(probs))
        all_embs.append(np.concatenate(embs))
    loader.dataset.offset = 0.5
    return ids, np.array(labels), np.mean(all_probs, axis=0), np.mean(all_embs, axis=0)


def train(model, train_loader, val_loader, class_weights, classes, args):
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.lr},
        {'params': model.head.parameters(), 'lr': args.head_lr},
    ], weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, len(train_loader), total_steps)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    best_f1, best_state, patience, history = -1.0, None, 0, []
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        loop = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{args.epochs}', leave=False)
        for videos, captions, labels, _ in loop:
            labels = labels.to(device)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                logits = model(videos.to(device, non_blocking=True), captions)
            loss = criterion(logits.float(), labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        _, val_labels, val_probs, _ = run_inference(model, val_loader)
        val_metrics = classification_metrics(val_labels, val_probs, classes)
        history.append({'epoch': epoch + 1, 'train_loss': total_loss / len(train_loader),
                        'val_accuracy': val_metrics['accuracy'], 'val_macro_f1': val_metrics['macro_f1']})
        print(json.dumps(history[-1]), flush=True)

        if val_metrics['macro_f1'] > best_f1:
            best_f1, patience = val_metrics['macro_f1'], 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            patience += 1
            if patience >= args.patience:
                print(f'Early stopping at epoch {epoch + 1}')
                break

    model.load_state_dict(best_state)
    return history


def main(args):
    set_seed(args.seed)
    clips_csv = os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv')
    captions_csv = args.generated_captions if args.generated_captions else None
    classes = class_names(clips_csv)
    df = load_split(clips_csv, args.fold, 'all', captions_csv=captions_csv)
    out_dir = os.path.join(args.save_dir, 'runs', args.name, f'fold{args.fold}')
    os.makedirs(out_dir, exist_ok=True)
    save_json(vars(args), os.path.join(out_dir, 'args.json'))

    if args.modality == 'video':
        model = VideoEncoder(args.model_name, len(classes), args.trainable_layers)
        processor = AutoImageProcessor.from_pretrained(args.model_name)
        image_stats = (processor.image_mean, processor.image_std)
        eval_columns = ['caption']  # unused for video, but keeps the loop uniform
    else:
        model = TextEncoder(args.model_name, len(classes), pooling=args.text_pooling)
        image_stats = ((0.5,) * 3, (0.5,) * 3)
        eval_columns = [c for c in ('caption', 'generated_caption') if c in df.columns]
    model.to(device)

    train_df, val_df = df[df['split'] == 'train'], df[df['split'] == 'val']
    train_loader = make_loader(train_df, classes, args, True, args.train_caption, image_stats)
    val_loader = make_loader(val_df, classes, args, False, args.train_caption, image_stats)

    train_labels = train_df['label'].map({c: i for i, c in enumerate(classes)}).values
    class_weights = torch.tensor(
        compute_class_weight('balanced', classes=np.arange(len(classes)), y=train_labels),
        dtype=torch.float, device=device)

    history = train(model, train_loader, val_loader, class_weights, classes, args)
    save_json(history, os.path.join(out_dir, 'history.json'))
    if args.save_checkpoint:
        torch.save(model.state_dict(), os.path.join(out_dir, 'model.pth'))

    # Evaluate on test and export embeddings for every clip in the fold
    embeddings = {'videoID': None, 'split': None, 'label': None}
    for column in eval_columns:
        test_clips = args.test_clips if args.modality == 'video' else 1
        ids, labels, probs, embs = run_inference(
            model, make_loader(df, classes, args, False, column, image_stats), test_clips)
        split = df.set_index('videoID').loc[ids, 'split'].values
        embeddings.update(videoID=np.array(ids), split=split, label=labels)
        embeddings[f'emb_{column}'] = embs

        test = split == 'test'
        suffix = '' if column == 'caption' or args.modality == 'video' else f'_{column}'
        metrics = classification_metrics(labels[test], probs[test], classes)
        save_json(metrics, os.path.join(out_dir, f'metrics_test{suffix}.json'))
        preds = pd.DataFrame(probs[test], columns=classes)
        preds.insert(0, 'label', [classes[i] for i in labels[test]])
        preds.insert(0, 'videoID', np.array(ids)[test])
        preds.to_csv(os.path.join(out_dir, f'preds_test{suffix}.csv'), index=False)
        print(f'[{column}] test acc={metrics["accuracy"]:.4f} macro_f1={metrics["macro_f1"]:.4f}')

    np.savez(os.path.join(out_dir, 'embeddings.npz'), classes=np.array(classes), **embeddings)
    print(f'Saved results to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 1: fine-tune a video or text encoder on one fold')
    parser.add_argument('--modality', choices=['video', 'text'], required=True)
    parser.add_argument('--name', required=True, help='Run name, results go to <save_dir>/runs/<name>/fold<k>')
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    parser.add_argument('--model_name', default=None)
    parser.add_argument('--train_caption', default='caption', choices=['caption', 'generated_caption'],
                        help='Caption column used to train the text encoder')
    parser.add_argument('--generated_captions', default='',
                        help='CSV with videoID,generated_caption (from scripts/generate_captions.py)')
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--trainable_layers', type=int, default=4)
    parser.add_argument('--text_pooling', choices=['cls', 'mean'], default='cls')
    parser.add_argument('--test_clips', type=int, default=1,
                        help='Temporal crops averaged at test time / embedding export (video only)')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None, help='Backbone learning rate')
    parser.add_argument('--head_lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_checkpoint', action='store_true')
    args = parser.parse_args()

    defaults = {
        'video': dict(model_name='facebook/timesformer-base-finetuned-k400', epochs=15, batch_size=8, lr=5e-5),
        'text': dict(model_name='distilbert-base-uncased', epochs=10, batch_size=32, lr=3e-5),
    }[args.modality]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    main(args)
