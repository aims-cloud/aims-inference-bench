import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# PE 모드: 2PE fusion 1개 디바이스. furiosa.runtime import 전에 지정
os.environ.setdefault("FURIOSA_DEVICES", "warboy(2)*1")

MODEL_NAME = "MLCommons ResNet-50 v1.5 (furiosa.models.vision.ResNet50)"
WORKER_NUM = 1
SEED = 1234


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def prepare_model():
    # Model Zoo ResNet50 의 FP32 원본을 사전 캘리브레이션 범위로 INT8 양자화
    import onnx
    from furiosa.models.vision import ResNet50
    from furiosa.optimizer import optimize_model
    from furiosa.quantizer import quantize

    resnet50 = ResNet50()
    fp32_model = onnx.load_model_from_string(resnet50.origin)
    optimized = optimize_model(fp32_model)
    return quantize(optimized, resnet50.tensor_name_to_range)


def create_session(quant_graph, batch):
    # 양자화 모델을 지정 배치로 컴파일하여 Warboy 러너 생성
    from furiosa.runtime.sync import create_runner

    runner = create_runner(quant_graph, batch_size=batch, worker_num=WORKER_NUM)
    try:
        from importlib.metadata import version
        runtime = f"furiosa-runtime {version('furiosa-runtime')}"
    except Exception:
        runtime = "furiosa.runtime.sync"
    return runner, runtime


def make_input(runner, batch):
    # 모델 입력 형상에 맞는 FP32 난수 입력을 1회 생성
    shape = list(runner.model.input(0).shape)
    x = np.random.default_rng(SEED + batch).standard_normal(shape).astype(np.float32)
    return [x], shape


def run_benchmark(runner, feed, warmup_sec, measure_sec):
    # 워밍업 후 지정 시간 동안 동기식 추론을 반복하며 1회 단위 지연시간(ms) 기록
    warm_end = time.perf_counter() + warmup_sec
    warm_count = 0
    while time.perf_counter() < warm_end:
        runner.run(feed)
        warm_count += 1

    start_utc = utc_now()
    t_begin = time.perf_counter()
    t_stop = t_begin + measure_sec
    latencies = []
    while time.perf_counter() < t_stop:
        t0 = time.perf_counter()
        runner.run(feed)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - t_begin
    end_utc = utc_now()
    return latencies, elapsed, warm_count, start_utc, end_utc


def summarize(latencies, batch, elapsed):
    # 지연시간 분포와 처리량 계산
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
    parser = argparse.ArgumentParser(description="NPU 기반 AI 추론 성능 측정 (ResNet-50, Warboy INT8)")
    parser.add_argument("-b", "--batch", type=int, required=True, help="배치 크기")
    parser.add_argument("-t", "--time", type=float, default=60, help="측정 시간(초), 기본 60")
    parser.add_argument("-w", "--warmup", type=float, default=10, help="워밍업 시간(초), 기본 10")
    parser.add_argument("-o", "--out", default="", help="결과 JSON 경로 (기본: npu_perf_b<배치>_<시각>.json)")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("배치 크기는 1 이상이어야 함")
    if args.time <= 0 or args.warmup < 0:
        parser.error("측정 시간은 0보다 커야 하고, 워밍업 시간은 0 이상이어야 함")

    runner, runtime = create_session(prepare_model(), args.batch)
    try:
        feed, shape = make_input(runner, args.batch)
        print(f"[INFO] {runtime}, 입력 {tuple(shape)}, 워밍업 {args.warmup}초, 측정 {args.time}초", flush=True)
        latencies, elapsed, warm_count, start_utc, end_utc = run_benchmark(runner, feed, args.warmup, args.time)
    finally:
        runner.close()
    stats = summarize(latencies, args.batch, elapsed)

    result = {
        "model": MODEL_NAME,
        "runtime": runtime,
        "device": os.environ["FURIOSA_DEVICES"],
        "precision": "INT8 (pre-calibrated ranges)",
        "measure_boundary": "preallocated host input -> runner.run() -> host output",
        "batch": args.batch,
        "input_shape": shape,
        "warmup_seconds": args.warmup,
        "warmup_count": warm_count,
        "measure_seconds": args.time,
        "worker_num": WORKER_NUM,
        "start_utc": start_utc,
        "end_utc": end_utc,
        **stats,
    }
    out = args.out or f"npu_perf_b{args.batch}_{datetime.now():%Y%m%d_%H%M%S}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"[RESULT] batch={args.batch} runs={stats['run_count']} avg={stats['avg_ms']:.3f}ms "
          f"p99={stats['p99_ms']:.3f}ms qps={stats['qps_images_per_sec']:.1f}", flush=True)
    print(f"[OK] {out}", flush=True)


if __name__ == "__main__":
    main()
    