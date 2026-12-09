# When do captions add information beyond video? Multimodal crime-event classification on UCF-CAP

Code for a study of **video + caption fusion** for 12-class crime-event classification on
UCF-CAP (captioned clips of UCF-Crime). The central question is
whether captions help a video classifier, and how much depends on **where the captions come from**:

- **predefined (human) captions** written by annotators, and
- **generated captions** produced by a vision–language model (Qwen2.5-VL), i.e. what a deployed system
  could obtain without a human in the loop.

<p align="center"><img src=".github/assets/framework.png" alt="Framework overview" width="900"></p>

## Main results

5-fold cross-validation grouped by source video; macro-F1, mean ± std over folds. Fusion uses frozen
CLIP ViT-L/14 video features and DistilBERT caption embeddings with an additive fusion head.

| Model | Macro-F1 |
|---|---|
| Video only (CLIP ViT-L/14) | 0.421 ± 0.041 |
| Zero-shot Qwen2.5-VL-7B | 0.303 ± 0.036 |
| Text only, generated captions | 0.345 ± 0.064 |
| Video + generated captions | 0.437 ± 0.049 |
| Text only, predefined captions | 0.596 ± 0.064 |
| Video + predefined captions | 0.625 ± 0.061 |

- Predefined captions add ~0.20 macro-F1 for every video encoder; generated captions add little and
  nothing significant once the video features are strong (CLIP, SigLIP).
- About 80% of the predefined-caption gain survives masking every word that names a crime category.
- Uncertainty (conformal prediction, ensemble entropy): predefined captions halve the conformal set
  size; generated captions barely change it.
- Giving the caption to the VLM in its prompt (in-context fusion) is 0.14–0.19 macro-F1 worse than the
  trained fusion; the VLM follows the caption over the frames, and its own captions make it worse.
- Richer temporal pooling (all frames, motion statistics, a temporal transformer) and full-frame input
  give no significant gain over 32 segment-centre frames.

All comparisons use paired bootstrap tests over source videos with Holm correction
(`scripts/significance.py`).

## Repository layout

```
data_loader/ucf_cap_cv.py         CV splits, TSN frame sampling, clip dataset
scripts/
  make_splits.py                  leakage-free 5-fold splits grouped by source video
  generate_captions.py            Qwen2.5-VL captions for every clip
  mask_captions.py                mask crime-category words (label-leakage check)
  zero_shot_vlm.py                zero-shot VLM classifier; captions in the prompt (in-context fusion)
  build_temporal_variants.py      all-frames / motion-statistics video features
  aggregate_results.py            mean ± std tables over folds
  significance.py                 paired bootstrap + McNemar tests, Holm correction
  uncertainty.py                  conformal prediction and predictive-uncertainty analysis
  vlm_context_analysis.py         summary of the in-context fusion ablation
  make_paper_assets.py            all paper tables and figures
src/
  unimodal/train_encoder.py       stage 1: fine-tune a video (TimeSformer) or text (DistilBERT, ...) encoder
  unimodal/extract_frozen.py      stage 1: frozen video features (CLIP, SigLIP, VideoMAE)
  unimodal/extract_frame_embeddings.py   per-frame CLIP embeddings (GPU or sharded CPU)
  unimodal/train_temporal.py      temporal transformer on frozen frame embeddings
  fusion/train_fusion.py          stage 2: video-only / text-only / concat / add / gated heads
  crossmodal/                     exploratory, not in the paper: predicting or generating
                                  (diffusion) caption embeddings from video
  utils/metrics.py                accuracy, macro-F1, ROC-AUC, PR-AUC
bash_scripts/                     SLURM jobs (numbered by stage) and run_*.sh pipelines
```

## Pipeline

Two stages, run per CV fold:

1. **Encoders.** Each modality is encoded on its own: video by a fine-tuned TimeSformer or a frozen
   image–text model (CLIP ViT-L/14, mean ⊕ max over 32 segment-centre frames); captions by a text
   encoder fine-tuned on the caption type it is tested on. Every clip's embedding is saved.
2. **Fusion.** Small heads are trained on the frozen embeddings (3 seeds per fold, best epoch on
   validation macro-F1), under three caption settings: predefined, generated, and trained on
   predefined but tested on generated.

Splits pool every clip on disk and use `StratifiedGroupKFold` by source video, so clips cut from the
same UCF-Crime video never appear in both training and test (the official UCF-CAP splits share source
videos between train and test).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data (not included) goes under `data/UcfCap/`: the UCF-CAP caption files in `captions/`
(`sents_*_lc_nopunc.txt`, `youtube_mapping.txt`) and one folder of frames per clip in
`YouTubeClips/<clip>/` (extract with `bash bash_scripts/01_extract_frames.sh`). Models are loaded from
Hugging Face; on offline compute nodes pass local paths (`--model_name`, `--model_path`, `MODELS=`).

## Running

The experiments were run on a SLURM cluster; each `bash_scripts/run_*.sh` submits one group of jobs with
dependencies (`VENV_PATH=/path/to/venv`, `MODELS=/dir/with/weights`):

| Script | What it runs |
|---|---|
| `run_all.sh` | splits → generated captions → TimeSformer and DistilBERT encoders → fusion |
| `run_improvements.sh` | frozen CLIP / SigLIP / VideoMAE features, captioner prompt and size ablations |
| `run_paper_extras.sh` | fusion runs with per-clip predictions, text-encoder ablation |
| `run_caption_masking.sh` | label-leakage check with masked captions |
| `run_temporal.sh` | all-frames, motion and temporal-transformer video variants |
| `run_caption_prediction.sh`, `run_diffusion_caption.sh` | exploratory cross-modal experiments |

Single steps run locally as well, e.g. for one fold:

```bash
python scripts/make_splits.py --save_dir data
python scripts/generate_captions.py --save_dir data --model_name Qwen/Qwen2.5-VL-7B-Instruct
python src/unimodal/extract_frozen.py --backbone clip --model_path openai/clip-vit-large-patch14 \
    --name video_clip_l14 --num_frames 32
python src/unimodal/train_encoder.py --modality text --name text_distilbert_generated --fold 0 \
    --train_caption generated_caption \
    --generated_captions data/UcfCap/splits/generated_captions_Qwen2.5-VL-7B-Instruct.csv
python src/fusion/train_fusion.py --fold 0 --name fusion_clip_l14 --video_run video_clip_l14 \
    --text_run text_distilbert_human --text_run_generated text_distilbert_generated --save_uq
```

Analyses, once all folds are done:

```bash
python scripts/aggregate_results.py --save_dir data
python scripts/significance.py --save_dir data
python scripts/uncertainty.py --run fusion_clip_l14
python scripts/zero_shot_vlm.py --name zeroshot_qwen7b \
    --conditions video:none video:generated video:human text:generated text:human
python scripts/vlm_context_analysis.py
python scripts/make_paper_assets.py
```

Results are written to `data/runs/<run>/fold<k>/`.
