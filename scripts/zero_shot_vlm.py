"""
Zero-shot baseline: ask a video-language model to pick the class directly.

The 12 classes are listed as lettered options (A, B, ...) and the class
probabilities are the softmax over the next-token logits of those letters, so
ROC/PR AUC are computable as for the trained models. No training is involved,
so every clip is scored once and metrics are reported on each CV test fold.

In-context fusion ablation: a caption can be added to the prompt, with or without the frames.
A condition is <input>:<caption>, input in {video, text}, caption in {none, generated, human,
masked_human}; e.g. video:none (the original baseline), video:generated, text:human. Several
conditions in one run share the loaded model and frames; each writes its own run directory
<name>_<input>_<caption> (or <name> alone for the single default condition video:none).

Output: <save_dir>/runs/<run>/predictions.csv and fold<k>/metrics_test_zeroshot.json
CPU fallback: --device cpu --shard k --num_shards n writes predictions_shard<k>.csv per run; then
--merge --num_shards n (no model needed) combines them and computes the metrics.
"""
import argparse
import os
import string
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.generate_captions import load_frames
from src.utils.metrics import classification_metrics, save_json

READABLE = {'RoadAccidents': 'Road accident'}
CAPTION_FILES = {'generated': 'generated_captions_Qwen2.5-VL-7B-Instruct.csv',
                 'masked_human': 'masked_human_captions.csv'}


def build_prompt(classes, caption=None, video=True):
    options = '\n'.join(f'{string.ascii_uppercase[i]}. {READABLE.get(c, c)}' for i, c in enumerate(classes))
    answer = 'Answer with the letter of the correct option only.'
    if video and caption is None:  # original baseline prompt, unchanged
        return ('This is a clip from a surveillance camera. Which of the following events does it show?\n'
                f'{options}\n{answer}')
    if video:
        return ('This is a clip from a surveillance camera. A description of the clip is also given.\n'
                f'Description: "{caption}"\n'
                f'Which of the following events does the clip show?\n{options}\n{answer}')
    return ('The following is a description of a clip from a surveillance camera.\n'
            f'Description: "{caption}"\n'
            f'Which of the following events does the clip show?\n{options}\n{answer}')


def load_captions(save_dir, clips, kind):
    if kind == 'none':
        return None
    if kind == 'human':
        return clips.set_index('videoID')['caption']
    df = pd.read_csv(os.path.join(save_dir, 'UcfCap', 'splits', CAPTION_FILES[kind]))
    captions = df.set_index('videoID')['generated_caption']
    missing = set(clips['videoID']) - set(captions.index)
    assert not missing, f'{kind} captions missing for {len(missing)} clips'
    return captions


def save_run(out_dir, clips, classes, probs):
    os.makedirs(out_dir, exist_ok=True)
    preds = pd.DataFrame(probs, columns=classes)
    preds.insert(0, 'label', clips['label'].values)
    preds.insert(0, 'videoID', clips['videoID'].values)
    preds.to_csv(os.path.join(out_dir, 'predictions.csv'), index=False)

    labels = clips['label'].map({c: i for i, c in enumerate(classes)}).values
    for k in sorted(clips['fold'].unique()):
        test = (clips['fold'] == k).values
        metrics = classification_metrics(labels[test], probs[test], classes)
        save_json(metrics, os.path.join(out_dir, f'fold{k}', 'metrics_test_zeroshot.json'))
        print(f'  fold {k}: acc={metrics["accuracy"]:.4f} macro_f1={metrics["macro_f1"]:.4f}')
    overall = classification_metrics(labels, probs, classes)
    print(f'  all clips: acc={overall["accuracy"]:.4f} macro_f1={overall["macro_f1"]:.4f}')
    print('  per-class F1:', {c: round(f, 3) for c, f in overall['per_class_f1'].items()}, flush=True)


def run_name(args, conditions, inp, cap):
    return args.name if conditions == [('video', 'none')] else f'{args.name}_{inp}_{cap}'


def merge(args, clips, classes, conditions):
    for inp, cap in conditions:
        out_dir = os.path.join(args.save_dir, 'runs', run_name(args, conditions, inp, cap))
        df = pd.concat([pd.read_csv(os.path.join(out_dir, f'predictions_shard{k:03d}.csv'))
                        for k in range(args.num_shards)]).set_index('videoID').loc[clips['videoID']]
        print(f'=== {os.path.basename(out_dir)}')
        save_run(out_dir, clips, classes, df[classes].values)


def main(args):
    clips = pd.read_csv(os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv'))
    classes = sorted(clips['label'].unique())
    if args.limit:
        clips = clips.head(args.limit)
    conditions = [tuple(c.split(':')) for c in args.conditions]
    if args.merge:
        return merge(args, clips, classes, conditions)
    if args.num_shards > 1:
        clips = clips.iloc[np.array_split(np.arange(len(clips)), args.num_shards)[args.shard]]
        torch.set_num_threads(args.threads)
    for inp, cap in conditions:
        assert inp in ('video', 'text') and cap in ('none', 'generated', 'human', 'masked_human')
        assert not (inp == 'text' and cap == 'none'), 'text input needs a caption'
    captions = {cap: load_captions(args.save_dir, clips, cap) for _, cap in conditions}

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map=args.device)
    processor = AutoProcessor.from_pretrained(args.model_name)
    processor.tokenizer.padding_side = 'left'

    def chat(caption, video):
        content = ([{'type': 'video'}] if video else []) + \
                  [{'type': 'text', 'text': build_prompt(classes, caption, video)}]
        return processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                             add_generation_prompt=True)

    for inp, cap in conditions:  # show one prompt per condition in the log
        example = None if cap == 'none' else captions[cap].loc[clips['videoID'].iloc[0]]
        print(f'--- prompt {inp}:{cap}\n{chat(example, inp == "video")}', flush=True)

    letter_ids = []
    for letter in string.ascii_uppercase[:len(classes)]:
        ids = processor.tokenizer.encode(letter, add_special_tokens=False)
        assert len(ids) == 1, f'letter {letter} is not a single token'
        letter_ids.append(ids[0])

    probs = {c: [] for c in conditions}
    need_video = any(inp == 'video' for inp, _ in conditions)
    for start in tqdm(range(0, len(clips), args.batch_size), mininterval=60):
        batch = clips.iloc[start:start + args.batch_size]
        videos = [load_frames(p, args.num_frames) for p in batch['video_path']] if need_video else None
        for inp, cap in conditions:
            texts = [chat(None if cap == 'none' else captions[cap].loc[v], inp == 'video') for v in batch['videoID']]
            kwargs = dict(videos=videos, videos_kwargs={'do_sample_frames': False}) if inp == 'video' else {}
            inputs = processor(text=texts, padding=True, return_tensors='pt', **kwargs).to(args.device)
            with torch.no_grad():
                logits = model(**inputs).logits[:, -1, letter_ids].float()
            probs[(inp, cap)].append(torch.softmax(logits, dim=1).cpu().numpy())

    for (inp, cap), p in probs.items():
        name = run_name(args, conditions, inp, cap)
        out_dir = os.path.join(args.save_dir, 'runs', name)
        if args.num_shards > 1:
            os.makedirs(out_dir, exist_ok=True)
            preds = pd.DataFrame(np.concatenate(p), columns=classes)
            preds.insert(0, 'label', clips['label'].values)
            preds.insert(0, 'videoID', clips['videoID'].values)
            preds.to_csv(os.path.join(out_dir, f'predictions_shard{args.shard:03d}.csv'), index=False)
            continue
        print(f'=== {name}')
        save_run(out_dir, clips, classes, np.concatenate(p))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Zero-shot VLM classification baseline')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    parser.add_argument('--model_name', default='Qwen/Qwen2.5-VL-7B-Instruct')
    parser.add_argument('--name', default='zeroshot_qwen2.5vl_7b')
    parser.add_argument('--conditions', nargs='+', default=['video:none'],
                        help='<video|text>:<none|generated|human|masked_human>')
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--merge', action='store_true', help='Combine CPU shard predictions (no model)')
    parser.add_argument('--limit', type=int, default=0, help='Only score the first N clips (for testing)')
    main(parser.parse_args())
