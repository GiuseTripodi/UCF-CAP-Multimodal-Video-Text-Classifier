"""
Embed the predefined (human) UCF-CAP captions with a frozen, general-purpose text encoder.

These embeddings are the regression targets of src/crossmodal/predict_caption_embedding.py.
The encoder is never trained on our labels, so the targets describe what the caption says
rather than which class it belongs to.

  clip   CLIP ViT-L/14 text tower + projection (768-d), same space as the CLIP video features
  mpnet  all-mpnet-base-v2, mean-pooled tokens (768-d), as sentence-transformers does

Output: <save_dir>/runs/caption_embeddings/<name>.npz with videoID, caption, emb (L2-normalised)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, CLIPModel

device = 'cuda' if torch.cuda.is_available() else 'cpu'


@torch.no_grad()
def embed(encoder, model_path, captions, batch_size=64):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = (CLIPModel if encoder == 'clip' else AutoModel).from_pretrained(model_path).to(device).eval()
    out = []
    for start in range(0, len(captions), batch_size):
        batch = tokenizer(captions[start:start + batch_size], padding=True, truncation=True,
                          return_tensors='pt').to(device)
        if encoder == 'clip':
            emb = model.get_text_features(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
        else:
            hidden = model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        out.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def main(args):
    clips = pd.read_csv(os.path.join(args.save_dir, 'UcfCap', 'splits', 'clips.csv'))
    emb = embed(args.encoder, args.model_path, clips['caption'].tolist())
    out_dir = os.path.join(args.save_dir, 'runs', 'caption_embeddings')
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, f'{args.encoder}.npz'), videoID=clips['videoID'].values,
             caption=clips['caption'].values, emb=emb)
    print(f'{args.encoder}: {emb.shape} -> {out_dir}/{args.encoder}.npz')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Embed human captions with a frozen text encoder')
    parser.add_argument('--encoder', choices=['clip', 'mpnet'], required=True)
    parser.add_argument('--model_path', required=True, help='HF id or local directory')
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '../../data'))
    main(parser.parse_args())
