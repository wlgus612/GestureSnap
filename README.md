# GESTURE SNAP — 영상 기반 제스처 분류

기존 수업 ActionMLP의 구조(2970→128→64→3), ReLU, Adam, 30 epochs, batch 16, lr 0.001, 30프레임, stride 15를 유지한 실행용 수정본입니다. 원본 춤 영상은 포함하지 않습니다.

## 설치 (Python 3.10 권장)
기존 ai_ml_final 가상환경이 있다면 먼저 활성화하십시오. 없는 경우:
```sh
conda create -n gesturesnap python=3.10 -y
conda activate gesturesnap
pip install -r requirements.txt
```
기존 환경을 사용할 때도 필수 패키지(특히 PyTorch, MediaPipe 버전)를 확인하십시오.

## 영상 구조
```text
data/raw_videos/{cancel,capture,filter_change}/
data/test_videos/{cancel,capture,filter_change}/
```
각 폴더에 실제 영상을 넣습니다. 같은 영상이 다른 split에 들어가지 않도록 하십시오.
기존 dance 데이터와 오래된 클래스별 keypoint는 별도 백업하십시오.
영상/키포인트 파일명에 개인의 실명은 사용하지 마십시오.

## 재실행 순서 (프로젝트 루트에서 실행)
```sh
python scripts/p1_create_raw_keypoints.py --split train
python scripts/p2_create_dataset.py --variant baseline
python scripts/p3_train_mlp.py --variant baseline
```
p1: 동영상별 world landmarks 추출 (검출되지 않은 프레임은 기존 코드처럼 제외). p2: 영상 단위로 80/20 분할 후 창 추출, p3: 원본 MLP 학습 및 검증.
results/baseline/validation.json 및 val_confusion.png, training.png 확인 후 오류 원인을 판단하십시오.
p2는 기존 p1_2의 바닥 높이 보정 대신 모델 입력에서 전처리를 수행합니다. baseline은 raw world coordinates 그대로 사용합니다.

체격 차이가 의심될 경우 후보 실험 (검증 결과로 진단을 먼저 기록):
```sh
python scripts/p2_create_dataset.py --variant normalized
python scripts/p3_train_mlp.py --variant normalized
```
normalized는 동일 분할과 모델을 유지하면서 골반 기준 위치 및 중앙값 몸통 길이로 크기를 보정합니다. MediaPipe world coordinates는 이미 골반 중심 기준이므로 이 실험은 주로 크기 차이를 검증합니다.
results/normalized와 results/baseline의 검증 결과를 비교하여 모델을 확정하십시오. 개선되지 않으면 baseline도 최종 선택 가능합니다.

선택한 모델에 대해서만 독립 테스트를 실행:
```sh
python scripts/p1_create_raw_keypoints.py --split test
python scripts/p4_predict.py --variant baseline --demo
```
최종 모델이 normalized라면 --variant normalized로 변경.
test_results.json/confusion.png에서 실제 결과 확인. demo_clips에는 영상 단위의 평균 예측과 정답을 표시하는 무음 예시 클립이 생성됩니다.
별도 편집기로 모든 클래스 및 실제 실패 사례를 포함하여 1~3분 영상으로 편집하십시오. 테스트에서 실패가 없다면 실패를 만들어내지 말고 실제 결과를 명시하고 새로운 독립 입력 조건에서 실패 여부를 관찰하십시오.
이 버전은 실시간 카메라 제어가 아닌 오프라인 영상 분류입니다.

## 결과 요약
실제 실험 후 검증/테스트 정확도와 실패 사례를 기입하십시오. 테스트 결과는 모델 선택에 사용하지 않습니다.
GitHub에는 원본 영상이나 데모 영상(개인정보)을 올리지 말고 코드 및 익명화된 키포인트, 사용한 학습 모델, 결과 요약을 올리십시오.
