# GESTURE SNAP

MediaPipe와 PyTorch를 활용한 신체 제스처 기반 카메라 조작 분류 프로젝트

## 1. Classes

| Label | 동작 |
|---|---|
| capture | 촬영 |
| cancel | 촬영 취소 |
| filter_change | 필터 변경 |

## 2. Dataset

- 직접 촬영한 영상 총 24개
- 학습 영상: 15개
- 검증 영상: 3개
- 독립 테스트 영상: 6개
- 입력 데이터: MediaPipe 3D Pose Keypoints
- Sequence Length: 30
- Stride: 15
- Input Shape: (30, 99)

## 3. Installation

Python 3.10 환경에서 실행한다.

```bash
conda create -n gesturesnap python=3.10 -y
conda activate gesturesnap
pip install -r requirements.txt
```

## 4. Training

GitHub에 포함된 키포인트 데이터를 사용하므로 원본 영상 없이 학습할 수 있다.

### Baseline

```bash
python scripts/p2_create_dataset.py --variant baseline
python scripts/p3_train_mlp.py --variant baseline
```

### Normalization

```bash
python scripts/p2_create_dataset.py --variant normalized
python scripts/p3_train_mlp.py --variant normalized
```

### Dropout

```bash
python scripts/p3_train_mlp.py --variant dropout
```

모든 실험은 동일한 데이터 분할 및 학습 조건을 사용하며, Baseline을 기준으로 하나의 조건만 변경하였다.

## 5. Independent Test

```bash
python scripts/p4_predict.py --variant baseline
```

독립 테스트에는 학습 및 검증에 참여하지 않은 인물의 키포인트를 사용하였다.

## 6. Demo

원본 테스트 영상이 로컬에 별도로 존재하는 경우 다음 명령어로 데모 영상을 생성할 수 있다.

```bash
python scripts/p4_predict.py --variant baseline --demo
```

원본 영상 및 데모 영상은 개인정보 보호를 위해 저장소에 포함하지 않았다.

## 7. Experiment Results

| Model | Window Validation Accuracy | Video Validation Accuracy |
|---|---:|---:|
| Baseline | 65.63% | 66.67% |
| Normalization | 65.63% | 66.67% |
| Dropout | 65.63% | 66.67% |

정규화와 Dropout을 적용했으나 검증 정확도가 개선되지 않았다. 따라서 가장 단순한 Baseline 모델을 최종 모델로 선정하였다.

### Independent Test Results

- Accuracy: 33.33% (2/6)
- Macro F1-score: 0.222

새로운 인물의 cancel과 filter_change 동작에서 오분류가 발생하였다. 이를 통해 데이터 다양성과 동작 특징 표현에 대한 추가 개선이 필요함을 확인하였다.

## 8. Repository Structure

```
GestureSnap/
├── checkpoints/
├── data/
│   ├── dataset/
│   ├── raw_keypoints/
│   └── test_keypoints/
├── results/
├── scripts/
├── .gitignore
├── README.md
└── requirements.txt
```

모든 실행 명령어는 프로젝트 루트를 기준으로 실행한다.
