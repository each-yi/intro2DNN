# SimCLR on WM-811K (team split)

[hgkahng/WaPIRL](https://github.com/hgkahng/WaPIRL)(MIT, `LICENSE_WaPIRL`)의 코드 구조를 그대로 따르고,
사전학습 방법만 WaPIRL(memory bank + PIRL loss) → SimCLR(in-batch negatives + NT-Xent)로 바꾼 코드입니다.
원본과 다른 부분은 코드에 `[team]`, `[simclr]`, `[fix]`, `[compat]` 주석으로 표시했습니다.

## 1. 데이터 (공용 split)
```
python process_wm811k.py --verify_sha
```
`./dataset/LSWMD.pkl` + `./WM811K_selected_team_split/` → `./data/wm811k/` (WaPIRL과 같은 `<subset>/<label>/<row_id>.png` 구조)

| 폴더 | 장수 | 기준 |
|---|---|---|
| unlabeled/ssl_pretrain | 10,000 | `ssl_pretrain == True` (AE·SimCLR 공통 사전학습) |
| unlabeled/ssl_valid | 1,000 | split=='val'의 미라벨 웨이퍼 (사전학습 loss 모니터링·best 저장용) |
| labeled/train_5 · train_20 · train_100 | 608 · 2,436 · 12,183 | `train_*` 열 |
| labeled/valid · test | 17,192 · 17,021 | split=='val' / 'test' 중 라벨 있는 행 |

## 2. SimCLR 사전학습 (WaPIRL README 기본값)
```
python run_simclr.py @experiments/pretrain_simclr.txt
```
ResNet-18 (1채널), crop augmentation (두 view 모두), batch 256, SGD 1e-2, cosine, 100 epoch, linear projector 128, τ = 0.07

## 3. Fine-tuning (팀 protocol.json 설정)
```
python run_classification.py @experiments/finetune_simclr.txt --label_ratio 20 --seed 42 \
    --pretrained_model_file ./checkpoints/wm811k/simclr/resnet.18/crop/<hash>/last_model.pt
```
Adam 1e-3 (고정, weight decay 0, scheduler 없음), batch 64, 15 epoch, dropout 0.5, augmentation 없음. 사전학습 없는 baseline은 `@experiments/supervised.txt`.

run 폴더마다 세 가지 기준의 test 결과가 저장됩니다.
| 파일 | 모델 선택 기준 |
|---|---|
| `best_f1_history.json` | valid macro-F1이 가장 높은 epoch (**팀 기준**: 15 epoch 중 best 점수) |
| `best_history.json` | valid loss가 가장 낮은 epoch (WaPIRL 기준) |
| `last_history.json` | 마지막 epoch |

3조건 × 10 seed 전부 (PowerShell):
```
$ckpt = "./checkpoints/wm811k/simclr/resnet.18/crop/<hash>/last_model.pt"
foreach ($r in 5,20,100) { foreach ($s in 42..51) {
  python run_classification.py @experiments/finetune_simclr.txt --label_ratio $r --seed $s --pretrained_model_file $ckpt } }
python summarize_results.py --which best_f1
```

## 4. 시각화 (제안서 3-3)
```
python visualize_results.py --checkpoint_root ./checkpoints --which best_f1     --embed "Random init=random" "SimCLR pretrained=<사전학습 last_model.pt>" "SimCLR fine-tuned 5%=<best_f1_model.pt>"
```
`checkpoints/figures/`에 저장: ① label 비율별 test macro-F1·accuracy, ② 클래스별 recall, ③ confusion matrix,
④ fine-tuning 학습곡선, ⑤ SimCLR 사전학습 곡선, ⑥ t-SNE feature embedding (`--embed`를 줄 때만).
같은 checkpoint 폴더 구조로 AE(`finetune_ae`)·CNN(`from_scratch`) 결과가 있으면 같은 그림에 함께 그려집니다.

## AE 담당자와 맞출 점
- 입력: `datasets/wm811k.py`의 `WM811K` + `WM811KTransform(mode='test')` → (1, 96, 96), 값 {0, 1, 2}
- 인코더: `models/resnet/ResNetBackbone(RESNET_BACKBONE_CONFIGS['18'], in_channels=1)`
- 체크포인트 key를 `'backbone'` 또는 `'encoder'`로 저장하면 `run_classification.py --pretrained_model_type ae`로 그대로 fine-tuning 가능
