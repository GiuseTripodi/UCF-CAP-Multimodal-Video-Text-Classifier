"""
Label-leakage check: mask words that name a crime category in the captions.

Human UCF-CAP captions were written by annotators who knew the category, so a caption may state the
label ("a man is robbing a store") rather than describe the scene. We replace class names and their
direct synonyms ("verdict words") with the [MASK] token, in the human captions and, for parity, in the
Qwen2.5-VL captions, and write both in the videoID,generated_caption format read by
src/unimodal/train_encoder.py. Words describing what is visible (fire, gun, police, car) are kept.

Also writes leakage statistics: per class, the share of captions containing any verdict word and the
share naming their own class.

Usage: python scripts/mask_captions.py [--save_dir data]
"""
import argparse
import json
import os
import re

import pandas as pd

# Class -> regex of words that state the category (class name, inflections, direct synonyms)
VERDICT = {
    'Abuse': r'abus\w*',
    'Arrest': r'arrest\w*',
    'Arson': r'arson\w*',
    'Assault': r'assault\w*',
    'Burglary': r'burglar\w*|break(?:s|ing)?[ -]in\w*|broke[ -]in\w*',
    'Explosion': r'explo(?:de|des|ded|ding|sion|sions|sive|sives)',
    'Fighting': r'fight\w*',
    'RoadAccidents': r'accident\w*|crash\w*|collid\w*|collision\w*',
    'Robbery': r'rob|robs|robbed|robbing|robber\w*',
    'Shooting': r'shoot\w*|shot|shots|gunshot\w*|gunfire',
    'Shoplifting': r'shoplift\w*',
    'Stealing': r'steal\w*|stole|stolen|theft\w*|thief|thieves',
}
PATTERNS = {c: re.compile(rf'\b(?:{p})\b', re.IGNORECASE) for c, p in VERDICT.items()}
ANY = re.compile(r'\b(?:' + '|'.join(VERDICT.values()) + r')\b', re.IGNORECASE)
MASK = '[MASK]'


def mask(text):
    return ANY.sub(MASK, str(text))


def leakage(df, column):
    rows = []
    for label, group in df.groupby('label'):
        text = group[column].astype(str)
        rows.append({'class': label, 'n': len(group),
                     'any_verdict_word': float(text.str.contains(ANY).mean()),
                     'own_class_word': float(text.str.contains(PATTERNS[label]).mean())})
    out = pd.DataFrame(rows)
    total = {'class': 'All', 'n': len(df),
             'any_verdict_word': float(df[column].astype(str).str.contains(ANY).mean()),
             'own_class_word': float((out['own_class_word'] * out['n']).sum() / len(df))}
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


def main(args):
    splits = os.path.join(args.save_dir, 'UcfCap', 'splits')
    clips = pd.read_csv(os.path.join(splits, 'clips.csv'))
    generated = pd.read_csv(os.path.join(splits, args.generated))
    df = clips.merge(generated, on='videoID', how='left')
    assert df['generated_caption'].notna().all()

    pd.DataFrame({'videoID': df['videoID'], 'generated_caption': df['caption'].map(mask)}).to_csv(
        os.path.join(splits, 'masked_human_captions.csv'), index=False)
    pd.DataFrame({'videoID': df['videoID'], 'generated_caption': df['generated_caption'].map(mask)}).to_csv(
        os.path.join(splits, 'masked_generated_captions.csv'), index=False)

    stats = {}
    for name, column in (('human', 'caption'), ('generated', 'generated_caption')):
        table = leakage(df, column)
        stats[name] = table.to_dict(orient='records')
        print(f'--- {name} captions')
        print(table.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    out_dir = os.path.join(args.save_dir, 'runs', 'caption_masking')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'leakage.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    examples = df[df['caption'].str.contains(ANY)].groupby('label').head(1)
    print('\nExamples (human -> masked):')
    for c, l in zip(examples['caption'], examples['label']):
        print(f'  [{l}] {c}\n      -> {mask(c)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--save_dir', default=os.path.join(os.path.dirname(__file__), '..', 'data'))
    parser.add_argument('--generated', default='generated_captions_Qwen2.5-VL-7B-Instruct.csv')
    main(parser.parse_args())
