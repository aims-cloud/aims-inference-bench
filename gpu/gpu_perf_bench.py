import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# TF32 비활성화: cuBLAS/cuDNN 초기화 전에 설정해야 하므로 onnxruntime import 전에 지정
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

MODEL_PATH = "/home/keti/resnet-models/2_resnet50_v1_opset11.onnx"
INTRA_OP_THREADS = 3
INTER_OP_THREADS = 1
SEED = 1234


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def prepare_model(path, batch):
    # 모델 파일을 확인하고, 입력 배치 차원이 고정돼 있으면 가변 배치 사본을 만들어 경로 반환
    if not os.path.isfile(path):
        raise SystemExit(f"[ERROR] 모델 파일이 없음: {path}")
    import onnx

    model = onnx.load(path)
    initializers = {t.name for t in model.graph.initializer}
    inputs = [t for t in model.graph.input if t.name not in initializers]
    if len(inputs) != 1:
        raise SystemExit(f"[ERROR] 입력 텐서는 1개여야 함: {[t.name for t in inputs]}")

    dim0 = inputs[0].type.tensor_type.shape.dim[0]
    fixed = dim0.dim_value if dim0.HasField("dim_value") else None
    if fixed is None or fixed == batch:
        return path

    for t in list(inputs) + list(model.graph.output):
        d = t.type.tensor_type.shape.dim[0]
        d.Clear()
        d.dim_param = "N"
    del model.graph.value_info[:]
    dyn_path = os.path.join("/tmp", Path(path).stem + "_dynbatch.onnx")
    onnx.save(model, dyn_path)
    print(f"[INFO] 배치 {fixed} 고정 모델을 가변 배치로 변환: {dyn_path}", flush=True)
    return dyn_path


def create_session(model_path):
    # CUDA 실행기와 FP32(TF32 비활성) 설정으로 ONNX Runtime 세션 생성
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = INTRA_OP_THREADS
    so.inter_op_num_threads = INTER_OP_THREADS
    cuda_options = {
        "device_id": 0,
        "arena_extend_strategy": "kNextPowerOfTwo",
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "do_copy_in_default_stream": 1,
        "use_tf32": 0,
    }
    sess = ort.InferenceSession(model_path, sess_options=so,
                                providers=[("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"])
    if "CUDAExecutionProvider" not in sess.get_providers():
        raise SystemExit(f"[ERROR] CUDA 실행기 비활성: {sess.get_providers()}")
    return sess, f"onnxruntime {ort.__version__}"


def make_input(sess, batch):
    # 모델 입력 형상에 맞는 FP32 난수 입력을 1회 생성
    inp = sess.get_inputs()[0]
    if inp.type != "tensor(float)":
        raise SystemExit(f"[ERROR] FP32 입력 모델이 아님: {inp.type}")
    shape = [batch] + list(inp.shape[1:])
    if not all(isinstance(d, int) and d > 0 for d in shape[1:]):
        raise SystemExit(f"[ERROR] 입력 형상을 결정할 수 없음: {inp.shape}")
    x = np.random.default_rng(SEED + batch).standard_normal(shape).astype(np.float32)
    return {inp.name: x}, shape


def run_benchmark(sess, feed, warmup_sec, measure_sec):
    # 워밍업 후 지정 시간 동안 동기식 추론을 반복하며 1회 단위 지연시간(ms) 기록
    warm_end = time.perf_counter() + warmup_sec
    warm_count = 0
    while time.perf_counter() < warm_end:
        sess.run(None, feed)
        warm_count += 1

    start_utc = utc_now()
    t_begin = time.perf_counter()
    t_stop = t_begin + measure_sec
    latencies = []
    while time.perf_counter() < t_stop:
        t0 = time.perf_counter()
        sess.run(None, feed)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - t_begin
    end_utc = utc_now()
    return latencies, elapsed, warm_count, start_utc, end_utc


def summarize(latencies, batch, elapsed):
    # 지연시간 분포와 처리량을 계산
    a = np.asarray(latencies, dtype=np.float64)
    images = batch * len(a)
    return {
        "run_count": int(len(a)),
        "images_total": int(images),
        "measure_actual_seconds": elapsed,
        "min_ms": float(a.min()),
        "avg_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p90_ms": float(np.percentile(a, 90)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "p999_ms": float(np.percentile(a, 99.9)),
        "max_ms": float(a.max()),
        "amortized_ms_per_image": float(a.mean() / batch),
        "qps_images_per_sec": float(images / elapsed),
    }


def main():
    parser = argparse.ArgumentParser(description="GPU 기반 AI 추론 성능 측정 (ResNet-50, ONNX Runtime FP32)")
    parser.add_argument("-b", "--batch", type=int, required=True, help="배치 크기")
    parser.add_argument("-t", "--time", type=float, default=60, help="측정 시간(초), 기본 60")
    parser.add_argument("-w", "--warmup", type=float, default=10, help="워밍업 시간(초), 기본 10")
    parser.add_argument("-o", "--out", default="", help="결과 JSON 경로 (기본: gpu_perf_b<배치>_<시각>.json)")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("배치 크기는 1 이상이어야 함")
    if args.time <= 0 or args.warmup < 0:
        parser.error("측정 시간은 0보다 커야 하고, 워밍업 시간은 0 이상이어야 함")

    sess, runtime = create_session(prepare_model(MODEL_PATH, args.batch))
    feed, shape = make_input(sess, args.batch)
    print(f"[INFO] {runtime}, 입력 {tuple(shape)}, 워밍업 {args.warmup}초, 측정 {args.time}초", flush=True)

    latencies, elapsed, warm_count, start_utc, end_utc = run_benchmark(sess, feed, args.warmup, args.time)
    stats = summarize(latencies, args.batch, elapsed)

    result = {
        "model": os.path.basename(MODEL_PATH),
        "runtime": runtime,
        "provider": sess.get_providers(),
        "precision": "FP32 (TF32 disabled)",
        "measure_boundary": "preallocated host input -> H2D -> inference -> D2H -> synchronize",
        "batch": args.batch,
        "input_shape": shape,
        "warmup_seconds": args.warmup,
        "warmup_count": warm_count,
        "measure_seconds": args.time,
        "intra_op_threads": INTRA_OP_THREADS,
        "inter_op_threads": INTER_OP_THREADS,
        "start_utc": start_utc,
        "end_utc": end_utc,
        **stats,
    }
    out = args.out or f"gpu_perf_b{args.batch}_{datetime.now():%Y%m%d_%H%M%S}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"[RESULT] batch={args.batch} runs={stats['run_count']} avg={stats['avg_ms']:.3f}ms "
          f"p99={stats['p99_ms']:.3f}ms qps={stats['qps_images_per_sec']:.1f}", flush=True)
    print(f"[OK] {out}", flush=True)


if __name__ == "__main__":
    main()
