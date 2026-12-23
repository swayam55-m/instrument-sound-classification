# Which Instrument Is Playing? — DS 340 Final Project

Swayam Mohanty, Mudra Patel · Boston University, Fall 2026

Classifies the instrument family (bass, brass, flute, guitar, keyboard, mallet, organ, reed, string, vocal) of a single 4-second note from the [NSynth](https://magenta.tensorflow.org/datasets/nsynth) dataset. It compares:
- a majority-class baseline,
- random forest / gradient boosting on hand-made MFCC features,
- a small CNN on log-mel-spectrograms,
- ImageNet-pretrained ResNet-18, both frozen and fine-tuned,

plus ablations on pretraining, augmentation, dropout, class balance and training-set size.

All code is in one notebook: **`code_submission_mudra_swayam.ipynb`**.

## Setup
```bash
pip install -r requirements.txt     # Python 3.12
```
Runs on CPU, Apple-Silicon GPU (MPS) or CUDA. The notebook tests MPS in a subprocess and falls back to CPU if it's broken. PyTorch 2.15 MPS crashes on macOS 14.5, for example. On a laptop CPU the ResNet runs take a few hours in total, so Google Colab with a GPU (below) is recommended. You need about 3 GB of free disk for the cached data. About 6.4 GB is downloaded in total, one file at a time; train files are deleted after caching.

## How to run
1. Open `code_submission_mudra_swayam.ipynb`.
2. Optional debug pass: set `QUICK_RUN = True` in the configuration cell (Section 1) and run all cells. This runs everything end to end on tiny data, in roughly 10–15 minutes, mostly downloading.
3. Set `QUICK_RUN = False` (the saved setting) and run all cells for the real experiments. Steps that are already done are skipped automatically: the caches in `data/cache/` and checkpoints in `checkpoints/` are reused. Pass `retrain=True` to `run_cnn` to force a model to retrain.

## Running on Google Colab (recommended: GPU, fast downloads)
1. At [colab.research.google.com](https://colab.research.google.com) choose **File → Upload notebook** and pick `code_submission_mudra_swayam.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**, and allow Google Drive access when asked. The first code cell installs the missing packages and moves into `MyDrive/DS340_instrument_project/`, so everything is saved there. If Colab disconnects, run all again and it resumes. Total time is roughly 1–1.5 h.
4. Download the executed notebook (**File → Download .ipynb**), plus `figures/` and `results/` from that Drive folder.

## Notebook sections
| Section | Contents |
|---|---|
| (first cell) | Colab setup; does nothing on a laptop |
| 1. Setup | Imports and configuration (`QUICK_RUN`, audio settings, device) |
| 2. Data access | Reads NSynth labels and downloads parquet files from Hugging Face |
| 3. From waveform to model inputs | `compute_logmel` and `extract_features` |
| 4. Build and cache the dataset | Balanced and natural training subsets; valid/test caches |
| 5. Exploratory data analysis | Class distribution and example spectrograms |
| 6. Evaluation helpers | Metrics, results log, confusion matrix, per-class report |
| 7. Baselines | Majority class, random forest and gradient boosting grids |
| 8. Deep models | Data loaders, augmentation, SmallCNN, training loop, ResNet-18, main models, ablations, improvement round |
| 9. Final evaluation | One-time evaluation of the chosen models on the test set |
| 10. Results figures | Test comparison, learning curve, confusion matrix, per-class F1, accuracy by source and pitch |
| 11. Demo | Plays a test note and shows its spectrogram and top-3 predictions |

## Layout
```
code_submission_mudra_swayam.ipynb  # the whole pipeline: data, models, experiments, figures, demo
requirements.txt                    # Python packages
data/raw/        # downloaded NSynth parquet files (valid, test)            [created by the notebook]
data/cache/      # cached log-mels + features (.npz) and metadata (.csv)    [created by the notebook]
checkpoints/     # trained model weights                                    [created by the notebook]
results/results.csv     # every experiment's validation/test scores
results/histories/      # per-epoch training curves (JSON)
figures/                # all figures used in the paper and slides
```

## Data
NSynth (Engel et al., 2017), CC BY 4.0, read from the Hugging Face parquet mirror `jg583/NSynth` using the official instrument-disjoint splits. `synth_lead` has no notes in the valid/test splits, so it is excluded, which leaves 10 classes.

## Attribution
- **Written by the team:** `compute_logmel` and `extract_features` (Section 3); the experiment plan from our proposal (Claude suggested some of the variation ideas there); the final model choices, the interpretation of results, and the paper.
- **Generated with Claude (Anthropic, Claude Code) and reviewed by the team:**
  - The notebook structure and scaffolding: the Colab setup cell, setup and configuration, data download and caching, EDA plots, evaluation helpers, experiment runner, final-evaluation and figure code, and the demo.
  - Code filled in at the team's request (2026-12-07): spectrogram augmentation (8.2), the SmallCNN architecture (8.3), the training loop with early stopping (8.4), the ResNet-18 adaptation (8.5), the tree hyperparameter grids (7), and the improvement-round models, including the ensemble (8.8).
