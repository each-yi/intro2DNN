# -*- coding: utf-8 -*-
"""
    run_classification.py + 작은 웨이퍼 오버샘플링 (edge_confusion_analysis.ipynb 9번 셀에서 사용)

    학습 세트(labeled/train_*)에서 지정 클래스(기본 edge-ring) 중 유효 다이 수가 --os_max_dies 이하인
    샘플을 --os_factor 배로 복제한다 (factor 1 = 원래 run_classification.py와 같은 데이터).
    valid / test 세트와 나머지 학습 설정은 run_classification.py 그대로이며, 라벨 데이터는 train_* 안에서만 쓴다.

    사용 예:
        python run_classification_sizeos.py @experiments/finetune_simclr.txt --pretrained_model_file <ckpt> \
            --label_ratio 5 --seed 42 --os_factor 5 --os_max_dies 1000 --checkpoint_root <dir>
"""

import os
import sys
import json
import argparse

import torch

import run_classification as rc
from datasets.wm811k import WM811K


_p = argparse.ArgumentParser(add_help=False)
_p.add_argument('--os_class', type=str, default='edge-ring', help='오버샘플링할 클래스')
_p.add_argument('--os_max_dies', type=int, default=1000, help='이 유효 다이 수 이하를 작은 웨이퍼로 봄')
_p.add_argument('--os_factor', type=int, default=1, help='작은 웨이퍼 샘플을 몇 배로 보일지 (1 = 그대로)')
_p.add_argument('--bb_lr_mult', type=float, default=1.0,
                help='백본 학습률 = learning_rate x 이 값 (헤드는 learning_rate 그대로). 1 = 원래와 같음')
OS_ARGS, _rest = _p.parse_known_args()
sys.argv = [sys.argv[0]] + _rest   # 나머지 인자는 원래 ClassificationConfig가 파싱


def n_valid_dies(path: str) -> int:
    """PNG 값: 0 = 웨이퍼 밖, 127 = 정상 다이, 255 = 불량 다이 -> 유효 다이(정상+불량) 수"""
    img = WM811K.load_image_cv2(path)
    return int((img > 63).sum())


class SizeOversampledWM811K(WM811K):
    def __init__(self, root, *args, **kwargs):
        super().__init__(root, *args, **kwargs)
        split = os.path.basename(os.path.normpath(root))
        if not split.startswith('train_'):
            return
        target = WM811K.label2idx[OS_ARGS.os_class]
        small = [s for s in self.samples if s[1] == target and n_valid_dies(s[0]) <= OS_ARGS.os_max_dies]
        n_before = len(self.samples)
        if OS_ARGS.os_factor > 1:
            self.samples = self.samples + small * (OS_ARGS.os_factor - 1)
        info = {**vars(OS_ARGS), 'split': split, 'n_small': len(small),
                'n_train_before': n_before, 'n_train_after': len(self.samples)}
        print('[size-oversample]', json.dumps(info), flush=True)
        SizeOversampledWM811K.info = info


rc.WM811K = SizeOversampledWM811K   # main_worker가 쓰는 WM811K를 교체 (나머지 코드는 그대로)

_orig_get_optimizer = rc.get_optimizer


def _get_optimizer(params, name, lr, weight_decay, **kwargs):
    """main_worker의 params = [backbone 그룹, classifier 그룹] -> 백본 그룹에만 lr x bb_lr_mult"""
    if OS_ARGS.bb_lr_mult != 1.0:
        params = [dict(params[0], lr=lr * OS_ARGS.bb_lr_mult)] + list(params[1:])
        print(f'[bb-lr] backbone lr = {lr * OS_ARGS.bb_lr_mult:g}, head lr = {lr:g}', flush=True)
    return _orig_get_optimizer(params=params, name=name, lr=lr, weight_decay=weight_decay, **kwargs)


rc.get_optimizer = _get_optimizer


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    rc.main()
    # 실행 기록: checkpoint_root에 남김 (config.json 옆에 두려면 hash 폴더를 알아야 해서 root에 저장)
    root = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == '--checkpoint_root'), None)
    if root is not None and hasattr(SizeOversampledWM811K, 'info'):
        seed = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == '--seed'), 'na')
        with open(os.path.join(root, f'size_oversample_seed{seed}.json'), 'w') as fp:
            json.dump(SizeOversampledWM811K.info, fp, indent=2)
