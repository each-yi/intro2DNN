# Comparative Study of Self-Supervised Learning for Label-Efficient Wafer Defect Classification

Introduction to Deep Neural Networks (SWE-3052), Fall 2026, final project.
Team: 오현주, 조형록, 채인영.

This project asks whether self-supervised pretraining on unlabeled wafer maps reduces the number of labels needed for WM-811K defect classification. It compares three methods on ResNet-18 backbones, a shared lot-disjoint split, and common supervised training settings:

1. **Supervised CNN (baseline)**: ResNet-18 trained from scratch. Includes an extra experiment that adds a radial (distance-from-center) input channel.
2. **Convolutional Autoencoder (AE)**: reconstruction pretraining, then fine-tuning.
3. **SimCLR**: contrastive pretraining (NT-Xent), then fine-tuning.

## Main results

Test set: 17,021 wafers. Values are medians over 10 classification seeds (42–51). The checkpoint is the epoch with the best validation Macro-F1.

| Method | 5% Macro-F1 | 20% Macro-F1 | 100% Macro-F1 | 5% Acc | 20% Acc | 100% Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Supervised CNN | 0.490 | 0.665 | **0.767** | 0.681 | 0.884 | 0.943 |
| AE (z64, 8-epoch pretraining) | **0.613** | **0.698** | 0.758 | **0.888** | 0.926 | **0.951** |
| SimCLR | 0.539 | 0.646 | 0.729 | 0.712 | **0.938** | 0.948 |

With 5% labels (608 wafers), AE pretraining gives the largest gain. At 100% of the capped training pool, the supervised CNN had the highest median Macro-F1, while AE and SimCLR had higher median accuracy. At 5%, adding radius raised median CNN Macro-F1 from 0.4897 to 0.5102 but lowered median accuracy from 68.15% to 59.21%. In the separate two-channel control experiment, radius improved Macro-F1 for 5 of 10 seeds. The project reports have the full analysis.

### AE follow-up: longer pretraining

Sections 13–17 of the AE notebook tune the pretraining settings on validation data. The selected 12-epoch encoder reached median test Macro-F1 scores of 0.634, 0.713 and 0.750 at 5%, 20% and 100% labels, with median accuracies of 0.877, 0.927 and 0.943. The main table keeps the original 8-epoch encoder.

### SimCLR follow-up: cosine decay

This follow-up is outside the common settings above. It replaces the constant fine-tuning learning rate with one warm-up epoch and cosine decay. The schedule was selected on validation Macro-F1. The table shows test results at 5% labels, over seeds 42–51. Means are shown with ± one standard deviation.

| Model | Learning rate | Mean Macro-F1 | Median Macro-F1 | Mean accuracy |
| --- | --- | ---: | ---: | ---: |
| SimCLR | constant | 0.506 ± 0.076 | 0.539 | 0.647 ± 0.283 |
| SimCLR | cosine | 0.631 ± 0.026 | 0.634 | 0.892 ± 0.027 |
| From scratch (SimCLR pipeline) | cosine | 0.520 ± 0.027 | 0.519 | 0.656 ± 0.096 |

With the same cosine schedule, SimCLR pretraining raised mean Macro-F1 by 0.112 over training from scratch. These numbers cannot be compared with the main table, because AE and the CNN baseline were not trained with this schedule.

## Folder structure

```
intro2DNN/
├── README.md                     this file
├── requirements.txt              Python dependencies
├── 1_CNN/
│   ├── WM811K_CNN_Submission.ipynb   CNN baseline + radial experiments (train, evaluate, analyze)
│   ├── cnn_results.zip               80 scores, 63 full prediction files (read by Section 8)
│   └── WM811K_selected_team_split/   shared split
├── 2_Autoencoder/
│   ├── WM811K_Autoencoder.ipynb      AE pretraining, candidate selection, tuning, fine-tuning, analysis
│   └── WM811K_selected_team_split/   shared split
└── 3_SimCLR/
    ├── README.md                     SimCLR details (Korean)
    ├── colab_simclr.ipynb            full SimCLR pipeline (executed on Colab T4)
    ├── colab_simclr_rotate.ipynb     optional rotation experiment (no saved outputs)
    ├── edge_confusion_analysis.ipynb Edge-Ring vs Edge-Loc error analysis, cosine-decay follow-up
    ├── process_wm811k.py             LSWMD.pkl -> PNG files using the shared split
    ├── run_simclr.py                 SimCLR pretraining
    ├── run_classification.py         fine-tuning / supervised training
    ├── run_classification_sizeos.py  fine-tuning variants for edge_confusion_analysis.ipynb
    ├── summarize_results.py          per-seed and median/mean/std tables
    ├── visualize_results.py          figures (label efficiency, recall, confusion, t-SNE)
    ├── experiments/                  argument files for the three runs
    ├── configs/ datasets/ layers/ models/ tasks/ utils/   source modules
    ├── LICENSE_WaPIRL                code structure adapted from hgkahng/WaPIRL (MIT)
    └── WM811K_selected_team_split/   shared split
```

The three `WM811K_selected_team_split/` folders are identical copies. Each method folder can therefore run on its own without path changes.

## Data

The raw dataset is **not included** because of its size (2.1 GB). Download `LSWMD.pkl` from Kaggle: <https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map>.

Expected SHA-256 for the original pickle when building the data from scratch:
`1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65`

Shared split (`WM811K_selected_team_split/`):

- Lot-disjoint train/val/test split (80/10/10). Nine classes: `none` plus 8 defect types.
- Labeled training budgets: 5% = 608, 20% = 2,436, 100% = 12,183 wafers. The 100% pool caps each class at 2,000 wafers, and the smaller budgets are nested subsets of it.
- Validation: 17,192 labeled wafers. Test: 17,021 labeled wafers.
- SSL pretraining pool: 10,000 unlabeled wafers from training lots. AE and SimCLR use the same pool.
- `team_split.csv.gz` stores, for each row of `LSWMD.pkl`, its split and its membership flags. `settings.json` and `protocol.json` record the sampling and training settings.

## Environment

```
pip install -r requirements.txt
```

All runs used a CUDA GPU:

| Part | Where it ran | Hardware | PyTorch |
| --- | --- | --- | --- |
| CNN (17 of the 20 Experiment B runs used Colab) | Kaggle | Tesla T4 | 2.11.0+cu130 |
| AE | Local Jupyter (Python 3.12) | RTX 4060 | 2.11.0+cu128 |
| SimCLR | Google Colab | Tesla T4 | 2.14.1+cu130 |

## How to run

Common supervised settings for the main comparison (from scratch for CNN, fine-tuning for AE and SimCLR): Adam (lr 1e-3, no weight decay), batch 64, 15 epochs, no augmentation, seeds 42–51, and the checkpoint with the best validation Macro-F1.

All three pipelines use 96 × 96 inputs. CNN and AE encode background, passing dies and failed dies as 0, 0.5 and 1. SimCLR uses 0, 1 and 2. CNN preserves the aspect ratio and zero-pads the shorter dimension. AE and the SimCLR classification pipeline resize directly to 96 × 96. This difference can change the shape of non-square maps and limits attribution of performance differences to pretraining alone.

### 1. Supervised CNN (`1_CNN/`)

**Review the archived results on CPU**

1. Extract the outer project ZIP. Start Jupyter with `1_CNN/` as the current directory. Keep `cnn_results.zip` compressed, next to `WM811K_CNN_Submission.ipynb`. Python 3.11+, Jupyter, NumPy, pandas and Matplotlib suffice for review. Use the full requirements for training.
2. Open the notebook in a fresh kernel, leave `TRAIN=False` and choose Run All. No GPU or raw wafer file is needed. Section 8 reports scores. Section 10 rebuilds the lot assignments from the original row IDs, labels and lots, checks all sampling flags, and reproduces the paired errors and confusion matrices. Check for the PASS line and the two matrices.
3. Optional Figure 1 in Section 11 requires the original verified `LSWMD.pkl`. Set `SHOW_RAW=True` and point `source` to the file. The PNGs in the results archive are historical plots. The notebook recomputes its figures from the CSV files.

**Evidence and limitations**

- Within `WM811K_selected_team_split/`, keep all six files together. `settings.json` defines the split and `protocol.json` records the shared baseline settings. Its Torch field describes the shared configuration. For actual CNN runtime versions see `wafer_recovery/environment.json` in the archive. Its split hash refers to the decompressed CSV.
- In `candidate_counts.csv`, A/B/C mean capped, proportional and balanced sampling. The ten 20% A/C pilot pairs in `paired_20.csv` are selection records. This file has no metric label or training histories. Pilot letters are independent of the CNN experiments A and B.
- A compares map only with map plus radius at all three budgets. B compares map plus zeros with map plus radius at 5% using SGD, batch 256, 100 epochs and cosine decay. B selects the lowest validation cross-entropy. The common validation Macro-F1 rule applies to A.
- The archive has 80 scores. All 60 A runs and three B runs include histories, class scores, predictions and confusion counts. The 17 remaining B scores are rounded transcriptions from Colab. Only seed 51 in B permits paired per-wafer analysis. Matching the transcription does not validate the missing original predictions. Rotation checks in the individual records require weights to repeat. Radial inputs were evaluated only for CNN.
- The saved notebook outputs were regenerated in review mode. Sections 8–10 always read the submitted archive. They do not automatically analyze a new training session.

**Retrain on Kaggle**

1. Attach the raw dataset and one `WM811K_selected_team_split/` folder. Use a fresh working directory and a GPU. Set `TRAIN=True` in Section 1. Run Sections 1–7 only. Use `DATA_OVERRIDE` and `SPLIT_OVERRIDE` if more than one file or split matches.
2. For 80 new runs keep `REBUILD_B=True`, `RUN_A=True`, `RUN_ROTATION=False`. The optional `REBUILD_B=False` mode uses 17 historical scores and schedules 63 runs. Never mix modes in one output folder.
3. Sections 6 and 7 check time limits of 140 and 60 minutes between jobs. Repeat Section 7 until the progress line shows 80/80. Inspect the source counts and `/kaggle/working/wafer_recovery/all_results.csv`. An incomplete run has fewer rows.
4. To resume within the same session, keep the directory and settings. For another session, attach your own saved training directory with its checkpoint files and environment metadata and set `RESUME_FROM` to that directory in Section 1. Use a fresh output path and the same configuration and hardware. Do not use the results-only archive to resume. Only load trusted checkpoints.

### 2. Convolutional Autoencoder (`2_Autoencoder/`)

1. Place `LSWMD.pkl` in `2_Autoencoder/`, or set the environment variable `WM811K_PICKLE` to its path.
2. Open `WM811K_Autoencoder.ipynb` with `2_Autoencoder/` as the working directory and run all cells.

**What the notebook does:**

- Sections 1–5: pretrain four AE candidates for 8 epochs each on the 10,000 unlabeled wafers. The candidates are latent sizes 32, 64 and 128, plus a denoising AE.
- Sections 7–12: select a candidate by validation Macro-F1 at 5% and 20%. The selected candidate is clean-z64. Then fine-tune it with all 10 seeds and report test results, class recall, confusion matrices and PCA.
- Sections 13–17: a local tuning pass over latent size, learning rate and pretraining length, which selects 12 epochs. It exports results in the same format as the SimCLR scripts.

The cache goes to `.wafer-cache/` and exported results go to `ae_team_results/`. Override these locations with `WM811K_CACHE` and `WM811K_TEAM_RESULTS`.

### 3. SimCLR (`3_SimCLR/`)

**Command line (from `3_SimCLR/`).** Replace RUN_ID below with the directory name created during pretraining.

```
python process_wm811k.py --wm811k_file ./dataset/LSWMD.pkl --verify_sha
python run_simclr.py @experiments/pretrain_simclr.txt
python run_classification.py @experiments/finetune_simclr.txt --label_ratio 5 --seed 42 \
    --pretrained_model_file ./checkpoints/wm811k/simclr/resnet.18/crop/RUN_ID/last_model.pt
python summarize_results.py --which best_f1
python visualize_results.py --checkpoint_root ./checkpoints --which best_f1
```

- Repeat `run_classification.py` for `--label_ratio` 5, 20 and 100 and `--seed` 42–51.
- Pretraining settings: ResNet-18, RandomResizedCrop on both views, batch 256, SGD 0.01 with cosine schedule, 100 epochs, linear projector of size 128, τ = 0.07.

**Colab (how the reported results were produced).**

1. Zip the contents of `3_SimCLR/` (the files, not the folder itself) into `simclr-wm811k-code.zip`.
2. Upload that zip and `LSWMD.pkl` (or a `dataset.zip` containing it) to `MyDrive/SimCLR/`.
3. Open `colab_simclr.ipynb`, select a T4 GPU, and run all cells. Set `DATA_ZIP` to 'LSWMD.pkl' for a raw file or keep 'dataset.zip' for an archive. Finished runs are skipped when the notebook is re-run.

`edge_confusion_analysis.ipynb` runs after `colab_simclr.ipynb`. It first studies the Edge-Ring vs Edge-Loc confusion at 5% labels, seed 42, on the validation set. It then tests changes to fine-tuning (oversampling, rotation, cosine decay) and confirms the selected cosine schedule on the test set with seeds 42–51.

To run one seed of the cosine follow-up from the command line:

```
python run_classification.py @experiments/finetune_simclr.txt --label_ratio 5 --seed 42 \
    --scheduler cosine --warmup_steps 1 --checkpoint_root ./checkpoints_cosine \
    --pretrained_model_file ./checkpoints/wm811k/simclr/resnet.18/crop/RUN_ID/last_model.pt
```

## Not included

- Raw data (`LSWMD.pkl`), the generated PNG files, and model weights, because of their size.
- Exploratory or intermediate files: the CNN rotation pilot, the first Kaggle run of the CNN notebook, the local and Kaggle SimCLR launcher notebooks, and quick-test checkpoints.

## References

1. Masci, J., Meier, U., Cireşan, D., & Schmidhuber, J. (2011). Stacked Convolutional Auto-Encoders for Hierarchical Feature Extraction. *ICANN*.
2. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A Simple Framework for Contrastive Learning of Visual Representations. *ICML*.
3. Kahng, H., & Kim, S. B. (2021). Self-Supervised Representation Learning for Wafer Bin Map Defect Pattern Classification. *IEEE Transactions on Semiconductor Manufacturing*.
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
5. Yuan, W., Yan, J., & Piao, M. (2025). Position-Aware Self-Supervised Learning for Wafer Map Defect Pattern Recognition. *IEEE Transactions on Instrumentation and Measurement*.
6. Wu, M.-J., Jang, J.-S. R., & Chen, J.-L. (2015). Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets. *IEEE Transactions on Semiconductor Manufacturing*.
7. Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *ICLR*.
8. hgkahng/WaPIRL: <https://github.com/hgkahng/WaPIRL> (MIT License).
