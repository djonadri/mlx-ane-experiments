#!/usr/bin/env python3
"""
Phase 9a: Direct ANE Dispatch via Private _ANEClient APIs (maderix approach).

Proves bare ANE dispatch works from Python using the maderix approach:
  1. Read model.mil + weights from .mlmodelc
  2. Create descriptor via modelWithMILText:weights:optionsPlist:
  3. Create model via inMemoryModelWithDescriptor: (class method)
  4. Pre-create temp dir with model.mil + weights/weight.bin
  5. Compile (QoS=21, options={}), Load, Evaluate

Results (d=128, 4 experts):
  - Compile: ~500ms (one-time)
  - Load: ~18ms (one-time)
  - Direct ANE dispatch: 0.087ms median (0.064ms min)
  - CoreML CPU_AND_NE: 0.061ms median (comparable)
  - d=2048 evaluation fails (model too large for direct dispatch path)

Usage:
    python scripts/test_ane_direct_trivial.py
"""
from __future__ import annotations

import ctypes
import ctypes.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import objc
from Foundation import NSArray, NSData, NSMutableDictionary, NSNumber
from IOSurface import IOSurfaceCreate

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Load private framework + ctypes
# ---------------------------------------------------------------------------

objc.loadBundle(
    "AppleNeuralEngine",
    bundle_path="/System/Library/PrivateFrameworks/AppleNeuralEngine.framework",
    module_globals=globals(),
)

_iosurface_lib = ctypes.CDLL(ctypes.util.find_library("IOSurface"))
_iosurface_lib.IOSurfaceLock.restype = ctypes.c_int
_iosurface_lib.IOSurfaceLock.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
_iosurface_lib.IOSurfaceUnlock.restype = ctypes.c_int
_iosurface_lib.IOSurfaceUnlock.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
_iosurface_lib.IOSurfaceGetBaseAddress.restype = ctypes.c_void_p
_iosurface_lib.IOSurfaceGetBaseAddress.argtypes = [ctypes.c_void_p]

ANEInMemoryModelDescriptor = objc.lookUpClass("_ANEInMemoryModelDescriptor")
ANEInMemoryModel = objc.lookUpClass("_ANEInMemoryModel")
ANERequest = objc.lookUpClass("_ANERequest")
ANEIOSurfaceObject = objc.lookUpClass("_ANEIOSurfaceObject")


# ---------------------------------------------------------------------------
# IOSurface helpers
# ---------------------------------------------------------------------------

def make_surface(alloc_size: int):
    """Create IOSurface via PyObjC (returns ObjC-bridged IOSurfaceRef)."""
    d = NSMutableDictionary.dictionary()
    d["IOSurfaceWidth"] = NSNumber.numberWithInt_(alloc_size)
    d["IOSurfaceHeight"] = NSNumber.numberWithInt_(1)
    d["IOSurfaceBytesPerElement"] = NSNumber.numberWithInt_(1)
    d["IOSurfaceBytesPerRow"] = NSNumber.numberWithInt_(alloc_size)
    d["IOSurfaceAllocSize"] = NSNumber.numberWithInt_(alloc_size)
    d["IOSurfacePixelFormat"] = NSNumber.numberWithInt_(0)
    return IOSurfaceCreate(d)


def write_surface(surface, data: np.ndarray):
    raw = objc.pyobjc_id(surface)
    _iosurface_lib.IOSurfaceLock(raw, 0, None)
    base = _iosurface_lib.IOSurfaceGetBaseAddress(raw)
    ctypes.memmove(base, data.tobytes(), data.nbytes)
    _iosurface_lib.IOSurfaceUnlock(raw, 0, None)


def read_surface(surface, shape, dtype=np.float16) -> np.ndarray:
    raw = objc.pyobjc_id(surface)
    _iosurface_lib.IOSurfaceLock(raw, 1, None)
    base = _iosurface_lib.IOSurfaceGetBaseAddress(raw)
    n_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buf = (ctypes.c_char * n_bytes).from_address(base)
    arr = np.frombuffer(bytes(buf), dtype=dtype).reshape(shape).copy()
    _iosurface_lib.IOSurfaceUnlock(raw, 1, None)
    return arr


# ---------------------------------------------------------------------------
# Direct ANE dispatch (maderix approach)
# ---------------------------------------------------------------------------

def benchmark_direct_ane(mlmodelc_path: Path, d_model: int, n_experts: int,
                         n_warmup: int = 20, n_iters: int = 500) -> dict | None:
    """Compile, load, and benchmark direct ANE dispatch."""
    print(f"\n{'=' * 60}")
    print(f"Direct ANE: {mlmodelc_path.name} (d={d_model})")
    print(f"{'=' * 60}")

    mil_bytes = (mlmodelc_path / "model.mil").read_bytes()
    weight_bytes = (mlmodelc_path / "weights" / "weight.bin").read_bytes()
    print(f"  MIL: {len(mil_bytes):,}B, Weights: {len(weight_bytes):,}B")

    # Descriptor
    mil_nsdata = NSData.dataWithBytes_length_(mil_bytes, len(mil_bytes))
    weight_nsdata = NSData.dataWithBytes_length_(weight_bytes, len(weight_bytes))
    wdict = NSMutableDictionary.dictionary()
    inner = NSMutableDictionary.dictionary()
    inner["offset"] = NSNumber.numberWithUnsignedLongLong_(64)
    inner["data"] = weight_nsdata
    wdict["@model_path/weights/weight.bin"] = inner

    desc = ANEInMemoryModelDescriptor.modelWithMILText_weights_optionsPlist_(
        mil_nsdata, wdict, None
    )
    model = ANEInMemoryModel.inMemoryModelWithDescriptor_(desc)
    if model is None:
        print("  FAILED: model creation")
        return None

    # Pre-create temp dir (critical for maderix approach)
    hex_id = model.hexStringIdentifier()
    tmp_dir = Path(tempfile.gettempdir()) / str(hex_id)
    (tmp_dir / "weights").mkdir(parents=True, exist_ok=True)
    (tmp_dir / "model.mil").write_bytes(mil_bytes)
    (tmp_dir / "weights" / "weight.bin").write_bytes(weight_bytes)

    empty_dict = NSMutableDictionary.dictionary()

    # Compile
    t0 = time.perf_counter()
    result = model.compileWithQoS_options_error_(21, empty_dict, None)
    compile_ms = (time.perf_counter() - t0) * 1e3
    ok = result[0] if isinstance(result, tuple) else result
    if not ok:
        print(f"  COMPILE FAILED ({compile_ms:.0f}ms)")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None
    print(f"  Compile: {compile_ms:.0f}ms")

    # Load
    t0 = time.perf_counter()
    result = model.loadWithQoS_options_error_(21, empty_dict, None)
    load_ms = (time.perf_counter() - t0) * 1e3
    ok = result[0] if isinstance(result, tuple) else result
    if not ok:
        print(f"  LOAD FAILED ({load_ms:.0f}ms)")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None
    print(f"  Load: {load_ms:.0f}ms, state={model.state()}")

    # IOSurfaces (16KB minimum for ANE)
    buf_size = max(d_model * 2, 16384)
    w_buf_size = max(n_experts * 2, 16384)

    io_x = make_surface(buf_size)
    io_w = make_surface(w_buf_size)
    io_out = make_surface(buf_size)

    x = np.random.randn(d_model).astype(np.float16)
    w = np.zeros(n_experts, dtype=np.float16)
    w[0] = 0.6
    w[1] = 0.4
    write_surface(io_x, x)
    write_surface(io_w, w)

    wx = ANEIOSurfaceObject.objectWithIOSurface_(io_x)
    ww = ANEIOSurfaceObject.objectWithIOSurface_(io_w)
    wo = ANEIOSurfaceObject.objectWithIOSurface_(io_out)

    req = ANERequest.requestWithInputs_inputIndices_outputs_outputIndices_weightsBuffer_perfStats_procedureIndex_(
        NSArray.arrayWithObjects_(wx, ww),
        NSArray.arrayWithObjects_(NSNumber.numberWithInt_(0), NSNumber.numberWithInt_(1)),
        NSArray.arrayWithObjects_(wo),
        NSArray.arrayWithObjects_(NSNumber.numberWithInt_(0)),
        None, None, NSNumber.numberWithInt_(0),
    )

    # Verify
    result = model.evaluateWithQoS_options_request_error_(21, empty_dict, req, None)
    ok = result[0] if isinstance(result, tuple) else result
    if not ok:
        print("  EVALUATE FAILED")
        try:
            model.unloadWithQoS_error_(21, None)
        except Exception:
            pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None

    out = read_surface(io_out, (d_model,))
    print(f"  Output[:4]: {out[:4]}")

    # Benchmark
    for _ in range(n_warmup):
        model.evaluateWithQoS_options_request_error_(21, empty_dict, req, None)

    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        model.evaluateWithQoS_options_request_error_(21, empty_dict, req, None)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)

    times = np.array(times)
    result = {
        "d_model": d_model,
        "n_experts": n_experts,
        "compile_ms": compile_ms,
        "load_ms": load_ms,
        "dispatch_mean_ms": float(times.mean()),
        "dispatch_median_ms": float(np.median(times)),
        "dispatch_min_ms": float(times.min()),
        "dispatch_max_ms": float(times.max()),
        "dispatch_p5_ms": float(np.percentile(times, 5)),
        "dispatch_p95_ms": float(np.percentile(times, 95)),
        "n_iters": n_iters,
    }

    print(f"\n  Direct ANE dispatch ({n_iters} calls):")
    print(f"    mean:   {result['dispatch_mean_ms']:.3f} ms")
    print(f"    median: {result['dispatch_median_ms']:.3f} ms")
    print(f"    min:    {result['dispatch_min_ms']:.3f} ms")
    print(f"    p95:    {result['dispatch_p95_ms']:.3f} ms")

    try:
        model.unloadWithQoS_error_(21, None)
    except Exception:
        pass
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return result


def benchmark_mlx(d_model: int, n_experts: int, d_ff: int,
                  weights_path: Path | None = None,
                  n_warmup: int = 20, n_iters: int = 500) -> dict:
    """Benchmark MLX SwitchGLU expert group (equivalent computation)."""
    import mlx.core as mx
    import mlx.nn as nn

    from models.transformer_block import SwitchGLU, TransformerConfig, TransformerStack

    print(f"\n{'=' * 60}")
    print(f"MLX SwitchGLU (d={d_model}, d_ff={d_ff}, {n_experts} experts)")
    print(f"{'=' * 60}")

    # Build SwitchGLU with matching weights if available
    if weights_path and weights_path.exists():
        config = TransformerConfig(
            d_model=d_model, d_ff=d_ff, n_experts=n_experts,
            n_layers=2, shared_expert_d_ff=d_ff,
        )
        stack = TransformerStack(config)
        import mlx.utils
        flat = mx.load(str(weights_path))
        stack.load_weights(list(flat.items()), strict=False)
        switch_mlp = stack.layers[0].mlp.switch_mlp
    else:
        mx.random.seed(42)
        switch_mlp = SwitchGLU(d_model, d_ff, n_experts)
        mx.eval(switch_mlp.parameters())

    # Input: same as CoreML — single token, top-2 expert indices
    x = mx.random.normal((1, 1, d_model))
    inds = mx.array([[[0, 1]]])  # top-2 indices
    mx.eval(x, inds)

    # Warmup
    for _ in range(n_warmup):
        y = switch_mlp(x, inds)
        mx.eval(y)

    # Benchmark
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        y = switch_mlp(x, inds)
        mx.eval(y)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)

    times = np.array(times)
    result = {
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "min_ms": float(times.min()),
        "p95_ms": float(np.percentile(times, 95)),
    }
    print(f"  MLX SwitchGLU: median={result['median_ms']:.3f}ms, "
          f"min={result['min_ms']:.3f}ms, p95={result['p95_ms']:.3f}ms")
    return result


def benchmark_coreml(mlpackage_path: str, d_model: int, n_experts: int,
                     n_warmup: int = 10, n_iters: int = 200) -> dict:
    """Benchmark CoreML predict() across all compute units."""
    import coremltools as ct

    results = {}
    for cu_label, cu in [
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
        ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
        ("ALL", ct.ComputeUnit.ALL),
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
    ]:
        mlmodel = ct.models.MLModel(mlpackage_path, compute_units=cu)
        x = np.random.randn(1, 1, d_model).astype(np.float32)
        w = np.zeros((1, 1, n_experts), dtype=np.float32)
        w[0, 0, 0] = 0.6
        w[0, 0, 1] = 0.4

        for _ in range(n_warmup):
            mlmodel.predict({"x": x, "expert_weights": w})

        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            mlmodel.predict({"x": x, "expert_weights": w})
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1e3)

        times = np.array(times)
        results[cu_label] = {
            "mean_ms": float(times.mean()),
            "median_ms": float(np.median(times)),
            "min_ms": float(times.min()),
            "p95_ms": float(np.percentile(times, 95)),
        }
        del mlmodel

    return results


def main():
    print("=" * 60)
    print("PHASE 9a: Direct ANE Dispatch — Size Limit Sweep")
    print("=" * 60)

    all_results = {}
    n_experts = 4

    # Sweep all available d_model sizes
    sizes = [128, 256, 512, 1024, 2048]

    # d_ff mapping (matches export configs)
    d_ff_map = {128: 512, 256: 1024, 512: 2048, 1024: 4096, 2048: 8192}

    for d_model in sizes:
        d_ff = d_ff_map[d_model]
        mlmodelc = Path(f"exported/d{d_model}/layer_0_expert_group_enum.mlmodelc")
        mlpkg = Path(f"exported/d{d_model}/layer_0_expert_group_enum.mlpackage")
        weights_path = Path(f"exported/d{d_model}/model_weights.safetensors")
        # Fallback to non-enum mlpackage
        if not mlpkg.exists():
            mlpkg = Path(f"exported/d{d_model}/layer_0_expert_group.mlpackage")

        # MLX benchmark
        mlx_r = benchmark_mlx(d_model, n_experts, d_ff,
                              weights_path=weights_path if weights_path.exists() else None)
        all_results[f"mlx_d{d_model}"] = mlx_r

        if mlmodelc.exists():
            weight_size = (mlmodelc / "weights" / "weight.bin").stat().st_size
            print(f"\n  Weight file: {weight_size / 1e6:.1f}MB")
            r = benchmark_direct_ane(mlmodelc, d_model, n_experts)
            if r:
                r["weight_size_mb"] = weight_size / 1e6
                all_results[f"direct_d{d_model}"] = r
            else:
                all_results[f"direct_d{d_model}"] = {
                    "status": "EVALUATE_FAILED",
                    "weight_size_mb": weight_size / 1e6,
                }
        else:
            print(f"\n  Skipping d={d_model}: no .mlmodelc found")

        if mlpkg.exists():
            print(f"\n{'=' * 60}")
            print(f"CoreML comparison (d={d_model})")
            print(f"{'=' * 60}")
            coreml_r = benchmark_coreml(str(mlpkg), d_model, n_experts)
            all_results[f"coreml_d{d_model}"] = coreml_r
            for cu, v in coreml_r.items():
                print(f"  {cu}: median={v['median_ms']:.3f}ms")

    # --- Summary ---
    print(f"\n{'=' * 60}")
    print("SUMMARY — Direct ANE Size Limit Sweep")
    print(f"{'=' * 60}")

    print(f"\n{'d_model':>7} {'Weights':>10} {'MLX':>12} {'Direct ANE':>15} {'CoreML NE':>12} {'CoreML GPU':>12}")
    print("-" * 75)
    for d_model in sizes:
        dk = f"direct_d{d_model}"
        ck = f"coreml_d{d_model}"
        mk = f"mlx_d{d_model}"

        # Weight size
        wt = all_results.get(dk, {})
        if isinstance(wt, dict) and "weight_size_mb" in wt:
            wt_str = f"{wt['weight_size_mb']:.1f}MB"
        else:
            wt_str = "?"

        # MLX
        if mk in all_results:
            mlx_str = f"{all_results[mk]['median_ms']:.3f}ms"
        else:
            mlx_str = "N/A"

        # Direct ANE
        if dk in all_results:
            r = all_results[dk]
            if isinstance(r, dict) and "dispatch_median_ms" in r:
                ane_str = f"{r['dispatch_median_ms']:.3f}ms"
            else:
                ane_str = "FAILED"
        else:
            ane_str = "N/A"

        # CoreML
        ne_str = gpu_str = "N/A"
        if ck in all_results:
            cr = all_results[ck]
            if "CPU_AND_NE" in cr:
                ne_str = f"{cr['CPU_AND_NE']['median_ms']:.3f}ms"
            if "CPU_AND_GPU" in cr:
                gpu_str = f"{cr['CPU_AND_GPU']['median_ms']:.3f}ms"

        print(f"{d_model:>7} {wt_str:>10} {mlx_str:>12} {ane_str:>15} {ne_str:>12} {gpu_str:>12}")

    # Save
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "phase9a_dispatch.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to results/phase9a_dispatch.json")


if __name__ == "__main__":
    main()
