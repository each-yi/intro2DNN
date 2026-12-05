# Comparative Study of Self-Supervised Learning for Label-Efficient Wafer Defect Classification

Introduction to Deep Neural Networks (SWE-3052), Fall 2026, final project.
Team: 오현주, 조형록, 채인영.

This project asks whether self-supervised pretraining on unlabeled wafer maps reduces the number of labels needed for WM-811K defect classification. It compares three methods on the same ResNet-18 backbone, the same lot-disjoint split, and the same fine-tuning protocol:

1. **Supervised CNN (baseline)**: ResNet-18 trained from scratch. Includes an extra experiment that adds a radial (distance-from-centre) input channel.
2. **Convolutional Autoencoder (AE)**: reconstruction pretraining, then fine-tuning.
3. **SimCLR**: contrastive pretraining (NT-Xent), then fine-tuning.

## Main results

Test set: 17,021 wafers. Values are medians over 10 fine-tuning seeds (42–51). The checkpoint is the epoch with the best validation Macro-F1.

| Method | 5% Macro-F1 | 20% Macro-F1 | 100% Macro-F1 | 5% Acc | 20% Acc | 100% Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Supervised CNN | 0.490 | 0.665 | **0.767** | 0.682 | 0.884 | 0.943 |
| AE (z64, 8-epoch pretraining) | **0.613** | **0.698** | 0.758 | **0.888** | 0.926 | **0.951** |
| SimCLR | 0.539 | 0.646 | 0.729 | 0.712 | **0.938** | 0.948 |

With 5% labels (608 wafers), AE pretraining gives the largest gain. With 100% labels, pretraining no longer helps. Adding the radial channel to the CNN did not clearly change Macro-F1 under any label budget. The report has the full analysis.

## Folder structure

```
final_submission/
├── README.md                     this file
├── requirements.txt              Python dependencies
├── 1_CNN/
│   ├── WM811K_CNN_Submission.ipynb   CNN baseline + radial experiments (train, evaluate, analyse)
│   ├── radial_utils.py               radial channel encoding (same as the notebook)
│   ├── radial_integration.ipynb      how to apply radial_utils.py to AE / SimCLR (not run)
│   ├── protocol.json                 CNN training protocol
│   ├── results_only(1).zip           archived results of all 80 CNN runs (read by Section 8)
│   └── WM811K_selected_team_split/   shared split
├── 2_Autoencoder/
│   ├── WM811K_Autoencoder.ipynb      AE pretraining, candidate selection, tuning, fine-tuning, analysis
│   └── WM811K_selected_team_split/   shared split
└── 3_SimCLR/
    ├── README.md                     SimCLR details (Korean)
    ├── colab_simclr.ipynb            full SimCLR pipeline (executed on Colab T4)
    ├── edge_confusion_analysis.ipynb Edge-Ring vs Edge-Loc error analysis
    ├── process_wm811k.py             LSWMD.pkl -> PNG files using the shared split
    ├── run_simclr.py                 SimCLR pretraining
    ├── run_classification.py         fine-tuning / supervised training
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

Every pipeline checks the file's SHA-256 before use:
`1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65`

Shared split (`WM811K_selected_team_split/`):

- Lot-disjoint train/val/test split (80/10/10). Nine classes: `none` plus 8 defect types.
- Labelled training budgets: 5% = 608, 20% = 2,436, 100% = 12,183 wafers. The 100% pool caps each class at 2,000 wafers, and the smaller budgets are nested subsets of it.
- Validation: 17,192 labelled wafers. Test: 17,021 labelled wafers.
- SSL pretraining pool: 10,000 unlabelled wafers from training lots. AE and SimCLR use the same pool.
- `team_split.csv.gz` stores, for each row of `LSWMD.pkl`, its split and its membership flags. `settings.json` and `protocol.json` record the sampling and training settings.

## Environment

```
pip install -r requirements.txt
```

All runs used a CUDA GPU:

| Part | Where it ran | Hardware | PyTorch |
| --- | --- | --- | --- |
| CNN | Kaggle | Tesla T4 | 2.11.0+cu130 |
| AE | Local Jupyter (Python 3.12) | RTX 4060 | 2.11.0+cu128 |
| SimCLR | Google Colab | Tesla T4 | 2.14.1+cu130 |

## How to run

Common fine-tuning protocol for all three methods: Adam (lr 1e-3, no weight decay), batch 64, 15 epochs, no augmentation, seeds 42–51, and the checkpoint with the best validation Macro-F1.

### 1. Supervised CNN (`1_CNN/`)

**View the results only (no GPU needed).** Keep `results_only(1).zip` next to the notebook and run Section 8 *Final results* on its own. It rebuilds the summary tables and plots from the archived results.

**Retrain on Kaggle.**

1. Add two inputs to a Kaggle notebook: the `qingyi/wm811k-wafer-map` dataset and an uploaded copy of `WM811K_selected_team_split/`.
2. Select a GPU (T4) and run Sections 1–7. The notebook finds `LSWMD.pkl` and `settings.json` under `/kaggle/input` and writes results to `/kaggle/working/wafer_recovery`.

**Experiments.**

- Experiment A: 1-channel baseline vs 2-channel radial, at 5%, 20% and 100%, using the team protocol.
- Experiment B: 2-channel zero control vs 2-channel radial at 5%. It uses the paper-style schedule: SGD with cosine schedule, 100 epochs, batch 256.

17 of the Experiment B scores were recovered from rounded Colab logs. These are marked `Colab rounded output` in the results.

`radial_integration.ipynb` only documents how to add the radial channel to AE or SimCLR. Those variants were not trained.

### 2. Convolutional Autoencoder (`2_Autoencoder/`)

1. Place `LSWMD.pkl` in `2_Autoencoder/`, or set the environment variable `WM811K_PICKLE` to its path.
2. Open `WM811K_Autoencoder.ipynb` with `2_Autoencoder/` as the working directory and run all cells.

**What the notebook does:**

- Sections 1–5: pretrain four AE candidates for 8 epochs each on the 10,000 unlabelled wafers. The candidates are latent sizes 32, 64 and 128, plus a denoising AE.
- Sections 7–12: select a candidate by validation Macro-F1 at 5% and 20%. The selected candidate is clean-z64. Then fine-tune it with all 10 seeds and report test results, class recall, confusion matrices and PCA.
- Sections 13–17: a local tuning pass over latent size, learning rate and pretraining length. It exports results in the same format as the SimCLR scripts.

The cache goes to `.wafer-cache/` and exported results go to `ae_team_results/`. Override these locations with `WM811K_CACHE` and `WM811K_TEAM_RESULTS`.

### 3. SimCLR (`3_SimCLR/`)

**Command line (from `3_SimCLR/`).**

```
python process_wm811k.py --wm811k_file ./dataset/LSWMD.pkl --verify_sha
python run_simclr.py @experiments/pretrain_simclr.txt
python run_classification.py @experiments/finetune_simclr.txt --label_ratio 5 --seed 42 \
    --pretrained_model_file ./checkpoints/wm811k/simclr/resnet.18/crop/<run>/last_model.pt
python summarize_results.py --which best_f1
python visualize_results.py --checkpoint_root ./checkpoints --which best_f1
```

- Repeat `run_classification.py` for `--label_ratio` 5, 20 and 100 and `--seed` 42–51.
- Pretraining settings: ResNet-18, RandomResizedCrop on both views, batch 256, SGD 0.01 with cosine schedule, 100 epochs, linear projector of size 128, τ = 0.07.

**Colab (how the reported results were produced).**

1. Zip the contents of `3_SimCLR/` (the files, not the folder itself) into `simclr-wm811k-code.zip`.
2. Upload that zip and `LSWMD.pkl` (or a `dataset.zip` containing it) to `MyDrive/SimCLR/`.
3. Open `colab_simclr.ipynb`, select a T4 GPU, and run all cells. Finished runs are skipped when the notebook is re-run.

`edge_confusion_analysis.ipynb` runs after `colab_simclr.ipynb`. It studies the Edge-Ring vs Edge-Loc confusion at 5% labels, seed 42, on the validation set.

## Not included

- Raw data (`LSWMD.pkl`), the generated PNG files, and model weights, because of their size.
- Exploratory or intermediate files: the CNN rotation pilot, the first Kaggle run of the CNN notebook, the local and Kaggle SimCLR launcher notebooks, and quick-test checkpoints.

## References

1. Masci, J., Meier, U., Cireşan, D., & Schmidhuber, J. (2011). Stacked Convolutional Auto-Encoders for Hierarchical Feature Extraction. *ICANN*.
2. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A Simple Framework for Contrastive Learning of Visual Representations. *ICML*.
3. Kahng, H., & Kim, S. B. (2021). Self-Supervised Representation Learning for Wafer Bin Map Defect Pattern Classification. *IEEE Transactions on Semiconductor Manufacturing*.
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
5. hgkahng/WaPIRL: <https://github.com/hgkahng/WaPIRL> (MIT License).
