# AIMS Inference Benchmark

**NVIDIA GPU 및 FuriosaAI Warboy NPU 기반 AI 추론 성능 측정 도구**

GPU와 NPU에서 ResNet-50 계열 이미지 분류 모델을 실행하고, 배치 크기에 따른 추론 지연시간과 처리량을 측정합니다. 워밍업 후 지정 시간 동안 동기식 추론을 반복하며, 실행 조건과 측정 결과를 JSON으로 저장합니다.

## 주요 기능

- 배치 크기, 워밍업 시간, 측정 시간 및 결과 저장 경로 지정
- 최소/평균/최대 및 p50/p90/p95/p99/p99.9 배치 지연시간 산출
- 이미지당 환산 처리 시간과 초당 처리 이미지 수(images/s) 산출
- 추론 호출 횟수, 처리 이미지 수, 실제 측정 시간 및 UTC 시작/종료 시각 기록
- GPU와 NPU 측정 코드를 별도 디렉터리로 구성

## 실행 방식

| 구분 | NVIDIA GPU | FuriosaAI Warboy NPU |
| --- | --- | --- |
| 실행 파일 | `gpu/gpu_perf_bench.py` | `npu/npu_perf_bench.py` |
| 모델 준비 | 로컬 ResNet-50 ONNX 모델 로드 | Model Zoo `ResNet50` 원본을 사전 캘리브레이션 범위로 양자화 |
| 런타임 | ONNX Runtime CUDA Execution Provider | `furiosa.runtime.sync` |
| 모델 연산 정밀도 | FP32, TF32 비활성화 설정 | INT8 |
| 호스트 입력 | 모델 입력 형상에 맞는 FP32 난수 배열 | 컴파일된 모델의 입력 형상에 맞는 FP32 난수 배열 |
| 기본 장치 설정 | CUDA `device_id=0` | `FURIOSA_DEVICES=warboy(2)*1` |

GPU와 NPU의 연산 정밀도가 다르므로 결과를 해석할 때 정밀도와 런타임 조건을 함께 명시합니다. 이미지 파일 로딩, 전처리, 정확도 평가는 측정에 포함하지 않습니다.

## 파일 구성

| 경로 | 역할 |
| --- | --- |
| `gpu/gpu_perf_bench.py` | GPU 모델 준비, 세션 생성, 입력 생성, 성능 측정 및 결과 저장 |
| `npu/npu_perf_bench.py` | NPU 모델 양자화, runner 생성, 입력 생성, 성능 측정 및 결과 저장 |
| `.gitignore` | 모델 파일과 기본 이름의 측정 결과 파일 등을 Git 추적에서 제외 |

각 실행 파일의 `prepare_model`, `create_session`, `make_input`, `run_benchmark`, `summarize` 함수가 모델 준비부터 결과 집계까지 담당합니다.

## 실행 환경

GPU, NPU가 설치된 각 서버에서 필요한 실행 환경을 구성합니다. 두 측정 프로그램은 각각 독립적으로 실행할 수 있습니다.

| 구분 | 필요 환경 |
| --- | --- |
| 공통 | Python 3, NumPy, ONNX |
| GPU | NVIDIA GPU·드라이버, CUDA·cuDNN, 환경과 호환되는 `onnxruntime-gpu`, FP32 ONNX 모델 |
| NPU | Warboy 장치·드라이버, 컴파일러 및 호환되는 FuriosaAI SDK와 Model Zoo 패키지 |

GPU의 ONNX Runtime 패키지는 설치된 CUDA, cuDNN과 호환되는 버전을 사용합니다. NPU는 `furiosa.runtime.sync`, `furiosa.models.vision`, `furiosa.optimizer`, `furiosa.quantizer`를 제공하는 Warboy SDK 환경이 필요합니다.

SDK 및 드라이버 설치는 사용 중인 환경에 맞춰 다음 공식 문서를 참고합니다.

- [ONNX Runtime CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- [FuriosaAI Warboy 및 SDK 문서](https://developer.furiosa.ai/docs/latest/ko/)
- [Furiosa Models](https://developer.furiosa.ai/furiosa-models/latest/)

## GPU 측정

### 1. 모델 경로 설정

`gpu/gpu_perf_bench.py`의 `MODEL_PATH`를 실제 ONNX 모델 경로로 수정합니다.

```python
MODEL_PATH = "/path/to/resnet50_v1_opset11.onnx"
```

FP32 모델을 사용하며, 내부 연산의 배치 호환성은 모델에 따라 확인이 필요합니다.

### 2. 실행

저장소 최상위 디렉터리에서 실행합니다.

```bash
# 배치 1, 워밍업 10초, 측정 60초
python3 gpu/gpu_perf_bench.py -b 1

# 배치와 시간을 지정하고 결과 파일 저장
python3 gpu/gpu_perf_bench.py -b 4 -w 10 -t 60 -o results/gpu_perf_b4.json
```

TF32는 `NVIDIA_TF32_OVERRIDE=0` 및 CUDA 실행기 옵션 `use_tf32=0`으로 비활성화합니다. GPU 장치 번호는 소스의 `cuda_options["device_id"]`에서 지정하며, 기본값은 `0`입니다.

## NPU 측정

FuriosaAI Model Zoo의 `ResNet50` 원본을 최적화한 뒤, 모델에 포함된 사전 캘리브레이션 범위를 적용해 INT8로 양자화합니다. 지정 배치 크기로 컴파일하고 동기식 runner를 생성해 실행합니다.

```bash
# 기본 장치 선택: warboy(2)*1, worker_num=1
python3 npu/npu_perf_bench.py -b 1

# 배치와 시간을 지정하고 결과 파일 저장
python3 npu/npu_perf_bench.py -b 8 -w 10 -t 60 -o results/npu_perf_b8.json
```

`FURIOSA_DEVICES`가 이미 설정되어 있으면 해당 값을 사용합니다. 예를 들어 다음과 같이 실행할 수 있습니다.

```bash
FURIOSA_DEVICES='warboy(2)*1' python3 npu/npu_perf_bench.py -b 1
```

worker 수를 변경하려면 소스의 `WORKER_NUM`을 수정합니다. 측정 종료 또는 실행 중 오류 발생 시 생성한 runner를 닫습니다.

## 공통 실행 옵션

| 옵션 | 설명 | 기본값 |
| --- | --- | --- |
| `-b`, `--batch` | 배치 크기 | 필수, `1` 이상 |
| `-t`, `--time` | 측정 시간(초) | `60` |
| `-w`, `--warmup` | 워밍업 시간(초) | `10` |
| `-o`, `--out` | 결과 JSON 경로 | 배치와 저장 시각을 포함한 파일명 |

```bash
python3 gpu/gpu_perf_bench.py --help
python3 npu/npu_perf_bench.py --help
```

측정 시간은 `0`보다 커야 하고 워밍업 시간은 `0` 이상이어야 합니다. 모델 준비·컴파일·세션 생성은 워밍업과 측정 구간에 포함하지 않습니다.

## 결과 지표

| JSON 키 | 의미 | 단위 |
| --- | --- | --- |
| `batch` | 한 번의 추론 호출에서 처리하는 이미지 수 | images/call |
| `run_count` | 측정 구간의 추론 호출 횟수 | 회 |
| `images_total` | 총 처리 이미지 수: `batch × run_count` | images |
| `measure_actual_seconds` | 측정 구간에서 실제로 경과한 시간 | s |
| `min_ms`, `avg_ms`, `max_ms` | 배치 단위 최소·평균·최대 지연시간 | ms |
| `p50_ms`, `p90_ms`, `p95_ms`, `p99_ms`, `p999_ms` | 배치 지연시간의 각 백분위 값 | ms |
| `amortized_ms_per_image` | 평균 배치 지연시간을 배치 크기로 나눈 값 | ms/image |
| `qps_images_per_sec` | 총 처리 이미지 수를 실제 측정 시간으로 나눈 처리량 | images/s |
| `warmup_count` | 워밍업 중 추론 호출 횟수 | 회 |
| `start_utc`, `end_utc` | 측정 시작·종료 시각 | UTC |

`p999_ms`는 p99.9를 의미합니다. 이미지당 환산 시간은 배치 내 이미지 한 장에 배분한 평균값이며, 개별 요청의 응답 지연시간과 구분합니다. `qps_images_per_sec`의 QPS는 이 코드에서 이미지 처리량을 뜻합니다.

측정 대상은 미리 생성한 호스트 입력으로 실행하는 `sess.run()` 또는 `runner.run()`의 동기 호출 시간입니다. 호스트 입출력을 포함하는 런타임 호출 경계로 해석하며, 순수 가속기 커널 시간과 구분합니다.

## JSON 출력 예시

아래는 일부 필드의 의미를 설명하기 위한 실측 결과 예시입니다.

```json
{
  "model": "MLCommons ResNet-50 v1.5 (furiosa.models.vision.ResNet50)",
  "runtime": "furiosa-runtime 0.10.2",
  "device": "warboy(2)*1",
  "precision": "INT8 (pre-calibrated ranges)",
  "measure_boundary": "preallocated host input -> runner.run() -> host output",
  "batch": 8,
  "input_shape": [
    8,
    3,
    224,
    224
  ],
  "warmup_seconds": 10,
  "warmup_count": 293,
  "measure_seconds": 60,
  "worker_num": 1,
  "start_utc": "2026-12-04T06:12:23.714289Z",
  "end_utc": "2026-12-04T06:13:23.716032Z",
  "run_count": 1755,
  "images_total": 14040,
  "measure_actual_seconds": 60.00171261202195,
  "min_ms": 27.574926003580913,
  "avg_ms": 34.184241205211094,
  "p50_ms": 34.1226439923048,
  "p90_ms": 36.425322806462646,
  "p95_ms": 37.8278021235019,
  "p99_ms": 43.00837761431467,
  "p999_ms": 50.29817847552477,
  "max_ms": 55.2018919843249,
  "amortized_ms_per_image": 4.273030150651387,
  "qps_images_per_sec": 233.99332100375656
}
```

JSON에는 모델명, 런타임, 입력 형상, 정밀도, 측정 경계, UTC 시각 및 전체 지연시간 통계가 함께 기록됩니다. `-o`를 생략하면 실행한 디렉터리에 `gpu_perf_b<배치>_<시각>.json` 또는 `npu_perf_b<배치>_<시각>.json`을 생성합니다. 지정한 출력 경로의 부모 디렉터리는 자동 생성합니다.

기본 이름의 결과 JSON과 ONNX·ENF·engine 등 모델 파일은 `.gitignore`에서 제외합니다. 측정 조건을 비교할 때에는 가속기 모델, 런타임 버전, 모델 정밀도, 배치 크기와 워밍업·측정 시간을 함께 기록합니다.
