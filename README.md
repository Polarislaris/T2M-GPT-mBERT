# Bilingual Text-to-Motion Extension on T2M-GPT

This repository extends T2M-GPT to support effective Chinese text input and bilingual (EN/ZH) evaluation with two mBERT-based variants:

- projection-only: frozen mBERT + trainable 768->512 projection.
- mBERT+projection: trainable mBERT last two encoder layers + trainable projection.

## 1. What Was Improved and How Chinese Input Works

### Core Improvements on T2M-GPT

1. Added an mBERT text encoder path in parallel with the original CLIP text encoder.
2. Added projection-only training to align mBERT text features into CLIP's 512-D conditioning space.
3. Added joint fine-tuning mode to train mBERT encoder layers 10 and 11 together with the projection layer.
4. Added bilingual evaluation pipeline on HumanML3D test split with fixed sampled prompts and automatic EN->ZH translation.
5. Added automatic checkpoint resolution to prioritize the latest joint checkpoint (`HML3D_mBERT_last2_proj`) and fallback to projection-only checkpoints.

### Effective Chinese Input Path

Chinese text is processed through the following path:

1. Chinese sentence -> mBERT tokenizer/encoder.
2. mBERT hidden feature (768-D) -> learned projection (512-D).
3. 512-D conditioning feature -> T2M-GPT transformer + VQ decoder.
4. Output motion -> `.npy` and `.gif` visualization.

This design keeps T2M-GPT's generation backbone unchanged while adapting multilingual semantics through mBERT and the projection bridge.

## 2. Results with Figures and CSV Tables

### Figures (generated from `output_eval_bilingual/*.csv`)

![Overall Delta by Run](img/bilingual_overall_delta_by_run.png)

![English Delta by Regime](img/bilingual_en_delta_by_regime.png)

![Chinese Delta by Regime](img/bilingual_zh_delta_by_regime.png)

### Data Sources

- Per-run detail: `img/bilingual_eval_run_detail.csv`
- Regime summary: `img/bilingual_eval_regime_summary.csv`
- Report text: `img/bilingual_eval_report.txt`

### Table A: Overall mBERT vs CLIP Delta by Run

Positive `delta_motion_mse_improve` and `delta_frame_gap_improve` means mBERT is better.

| Run | Regime | Pairs Success | delta_text_cos | delta_motion_cos | delta_motion_mse_improve | delta_frame_gap_improve |
|---|---|---:|---:|---:|---:|---:|
| HML3D_TEST100_EN_ZH_20260419_124233 | projection-only | 54 | 0.1792 | 0.2956 | 0.0152 | 27.6296 |
| HML3D_TEST100_EN_ZH_LAST2_20260419_144426 | mBERT+projection | 54 | 0.1774 | 0.2235 | -0.0167 | -3.0370 |

### Table B: EN/ZH GT Metric Delta by Regime (mBERT - CLIP style)

For MSE/GAP columns below, positive value means mBERT improves because the table stores `CLIP - mBERT`.

| Regime | delta_en_cos | delta_en_mse_improve | delta_en_gap_improve | delta_zh_cos | delta_zh_mse_improve | delta_zh_gap_improve |
|---|---:|---:|---:|---:|---:|---:|
| projection-only | -0.0767 | -0.1169 | -32.0000 | 0.0418 | 0.0392 | -14.7407 |
| mBERT+projection | -0.0285 | -0.0637 | -7.1481 | 0.0629 | 0.1108 | -5.8519 |

### Short Interpretation

1. Chinese quality (`delta_zh_cos`, `delta_zh_mse_improve`) is positive for both regimes, and `mBERT+projection` gives the strongest Chinese MSE gain.
2. English metrics remain weaker than CLIP baseline in both regimes, but `mBERT+projection` is less negative than projection-only.
3. Frame-gap alignment still lags CLIP in both EN and ZH for these runs.
4. Only 54/100 sampled pairs had valid GT references, so the trend is informative but should be re-checked after GT coverage filtering.

## 3. All GIF Demos from `demo_outputs`

Below are all GIF animations currently found under `demo_outputs/`.

| Demo A | Demo B |
|---|---|
| `projection-only-EN.gif`<br>![20260419_130019_proj_EN](demo_outputs/20260419_130019_proj_EN.gif) | `projection-only-CH.gif`<br>![20260419_131208_proj_CH](demo_outputs/20260419_131208_proj_CH.gif) |
| `basic-CH.gif`<br>![20260419_131355_CLIP_CH](demo_outputs/20260419_131355_CLIP_CH.gif) | `basic-EN.gif`<br>![20260419_132140_CLIP_EN](demo_outputs/20260419_132140_CLIP_EN.gif) |
| `mBERT-EN.gif`<br>![20260419_150209_mBERT](demo_outputs/20260419_150209_mBERT.gif) | `mBERT-CH.gif`<br>![20260419_150357](demo_outputs/20260419_150357.gif) |

## 4. One-Sentence Role for Each Added Script in `scripts/`

| File | One-Sentence Purpose |
|---|---|
| `scripts/setup_gpu_env.sh` | Creates a GPU-ready environment and installs/downloads required dependencies and assets. |
| `scripts/train_projection.py` | Trains only the mBERT-to-CLIP projection while freezing all mBERT parameters. |
| `scripts/run_train_projection.sh` | Launches projection-only training on HumanML3D with default hyperparameters. |
| `scripts/train_mbert_last2_projection.py` | Jointly trains mBERT encoder last two layers and the projection layer toward CLIP text features. |
| `scripts/run_train_mbert_last2_projection.sh` | Runs last-two-layer joint training and optionally warm-starts from a projection-only checkpoint. |
| `scripts/text2motion_prompt.py` | Generates motion from a single prompt using the CLIP baseline text-conditioning path. |
| `scripts/text2motion_prompt_mbert.py` | Generates motion from a single prompt using mBERT and loads either projection-only or joint checkpoints. |
| `scripts/run_text_prompt.sh` | Provides a simple launcher for single-prompt motion generation. |
| `scripts/run_text_prompt_mbert.sh` | Runs mBERT single-prompt inference and auto-resolves the best available checkpoint. |
| `scripts/sun_text_prompt.sh` | Acts as a compatibility wrapper that forwards commands to `run_text_prompt_mbert.sh`. |
| `scripts/eval_bilingual.py` | Runs bilingual EN/ZH evaluation on HumanML3D and compares mBERT variants against CLIP and GT. |
| `scripts/run_eval_bilingual.sh` | Provides one-command GPU execution for the bilingual evaluation workflow. |
| `scripts/run_official_t2m_eval.sh` | Runs official T2M evaluation settings for baseline parity checks. |

## 5. Bash Commands You Can Copy

### Run bilingual evaluation (`eval_bilingual`)

```bash
cd /scratch/xy68/NLP/T2M-GPT && bash scripts/run_eval_bilingual.sh HML3D_TEST100_EN_ZH_LAST2_$(date +%Y%m%d_%H%M%S)
```

### Run one sentence and get a generated GIF

```bash
cd /scratch/xy68/NLP/T2M-GPT && bash scripts/run_text_prompt_mbert.sh "a person walks forward and waves"
```

The generated motion GIF and arrays are saved under `demo_outputs/`.
