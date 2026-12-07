"""
Generate one-sentence captions for every UCF-CAP clip with a video-language model.

These captions stand in for what a deployed system could actually obtain
(no human in the loop). No prompt names the classes, so the captioner is not
turned into a zero-shot classifier; v2 only steers it towards unusual events.

Output: CSV with columns videoID, generated_caption
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_loader.ucf_cap_cv import segment_indices

PROMPTS = {
    # v1: neutral description of the main action
    'v1': ('Describe the main action happening in this video in one short sentence '
           'of 5 to 12 words. Mention who is involved and what they are doing.'),
    # v2: steer attention to anomalous events, still without naming any class
    'v2': ('This is a clip from a surveillance camera. In one sentence of 8 to 20 words, '
           'describe any unusual, suspicious, violent or dangerous activity you see, '
           'saying who is involved and what they do. If nothing unusual happens, '
           'describe the main action.'),
}


def load_frames(path, num_frames):
    frame_paths = sorted(glob.glob(os.path.join(path, '*.jpg')))
    indices = segment_indices(len(frame_paths), num_frames, random_offset=False)
    return np.stack([np.asarray(Image.open(frame_paths[i]).convert('RGB')) for i in indices])


def normalise(caption):
    """Match the UCF-CAP style: lowercase, no punctuation."""
    caption = caption.strip().split('\n')[0].lower()
    caption = re.sub(r'[^a-z0-9\s]', ' ', caption)
    return ' '.join(caption.split())


def main(args):
    clips = pd.read_csv(os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv'))
    out_path = args.output or os.path.join(args.save_dir, 'UcfCap', 'splits',
                                           f'generated_captions_{args.model_name.rstrip("/").split("/")[-1]}'
                                           + ('' if args.prompt == 'v1' else f'_{args.prompt}') + '.csv')

    done = {}
    if os.path.exists(out_path):
        done = dict(pd.read_csv(out_path).values)
        print(f'Resuming: {len(done)} captions already generated')
    todo = clips[~clips['videoID'].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map='cuda')
    processor = AutoProcessor.from_pretrained(args.model_name)
    processor.tokenizer.padding_side = 'left'
    messages = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPTS[args.prompt]}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    results = list(done.items())
    for start in tqdm(range(0, len(todo), args.batch_size)):
        batch = todo.iloc[start:start + args.batch_size]
        videos = [load_frames(p, args.num_frames) for p in batch['video_path']]
        inputs = processor(text=[prompt] * len(videos), videos=videos, padding=True,
                           return_tensors='pt', videos_kwargs={'do_sample_frames': False}).to('cuda')
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        texts = processor.batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        results.extend(zip(batch['videoID'], map(normalise, texts)))

        if (start // args.batch_size) % 20 == 0:
            pd.DataFrame(results, columns=['videoID', 'generated_caption']).to_csv(out_path, index=False)

    pd.DataFrame(results, columns=['videoID', 'generated_caption']).to_csv(out_path, index=False)
    print(f'Saved {len(results)} captions to {out_path}')
    preview = pd.read_csv(out_path).merge(clips[['videoID', 'caption', 'label']])
    print(preview.sample(min(10, len(preview)), random_state=0).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate clip captions with Qwen2.5-VL')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    parser.add_argument('--model_name', default='Qwen/Qwen2.5-VL-7B-Instruct')
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--output', default='')
    parser.add_argument('--prompt', choices=sorted(PROMPTS), default='v1')
    parser.add_argument('--limit', type=int, default=0, help='Only caption the first N clips (for testing)')
    main(parser.parse_args())
