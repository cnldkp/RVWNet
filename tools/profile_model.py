#!/usr/bin/env python3
"""Profile a RVWNet model on its configured validation split."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _ConfigOptionsAction(argparse.Action):
    """Parse MMEngine-style ``key=value`` overrides without a hard import."""

    def __call__(self, parser, namespace, values, option_string=None):
        options = {}
        for item in values:
            if "=" not in item:
                raise argparse.ArgumentError(
                    self, f"expected key=value, got {item!r}")
            key, raw_value = item.split("=", 1)
            try:
                value = ast.literal_eval(raw_value)
            except (SyntaxError, ValueError):
                value = raw_value
            options[key] = value
        setattr(namespace, self.dest, options)


def runtime_metadata(torch: Any) -> Dict[str, Any]:
    """Capture thread settings that can materially affect CPU/GPU timing."""
    return {
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
    }


def count_parameters(model: Any) -> Dict[str, int]:
    parameters = list(model.parameters())
    return {
        "total": int(sum(parameter.numel() for parameter in parameters)),
        "trainable": int(
            sum(parameter.numel() for parameter in parameters
                if parameter.requires_grad)),
    }


def count_called_module_parameters(called_modules: Iterable[Any]
                                   ) -> Dict[str, int]:
    """Count direct parameters owned by modules reached by the forward pass.

    Parameters are collected from every called module, not only leaf modules.
    This includes parameters declared directly on a composite module while
    still avoiding double counting shared parameters across parent/child
    modules.
    """
    used_parameters = {}
    for module in called_modules:
        for parameter in module.parameters(recurse=False):
            used_parameters[id(parameter)] = parameter
    parameters = list(used_parameters.values())
    return {
        "total": int(sum(parameter.numel() for parameter in parameters)),
        "trainable": int(sum(parameter.numel() for parameter in parameters
                              if parameter.requires_grad)),
    }


def count_inference_parameters(model: Any,
                               prepared: Mapping[str, Any]) -> Dict[str, int]:
    """Count parameters owned by modules reached by one inference pass."""
    import torch

    called_modules = set()
    handles = [module.register_forward_pre_hook(
        lambda current, _inputs: called_modules.add(current))
        for module in model.modules()]
    # ``_forward`` is called directly by the profiler, so the model root's
    # forward hook is bypassed. Its direct parameters are nevertheless part
    # of the executed inference entry point.
    called_modules.add(model)
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            _forward_prepared(model, prepared)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return count_called_module_parameters(called_modules)


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("values must not be empty")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_times(times_s: Sequence[float]) -> Dict[str, float]:
    if not times_s:
        raise ValueError("times_s must not be empty")
    mean_s = statistics.fmean(float(value) for value in times_s)
    return {
        "mean_ms": round(mean_s * 1000.0, 6),
        "std_ms": round(statistics.pstdev(times_s) * 1000.0, 6),
        "p50_ms": round(_percentile(times_s, 0.50) * 1000.0, 6),
        "p95_ms": round(_percentile(times_s, 0.95) * 1000.0, 6),
        "fps": round(1.0 / mean_s, 6) if mean_s > 0 else 0.0,
        "num_measurements": len(times_s),
    }


def _format_metric(value: Any, scale: float = 1.0) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value) / scale:.3f}"
    except (TypeError, ValueError):
        return "N/A"


def format_paper_metrics(result: Mapping[str, Any]) -> tuple[str, str]:
    header = (
        "Params (M) | MACs (G) | FLOPs (G) | Peak Mem (GB) | "
        "Latency (ms) | FPS"
    )
    parameters = result.get("parameters", {})
    compute = result.get("compute", {})
    inference = result.get("inference", {})
    values = [
        _format_metric(parameters.get("inference_active_m")),
        _format_metric(compute.get("macs"), scale=1e9),
        _format_metric(compute.get("flops"), scale=1e9),
        _format_metric(inference.get("peak_memory_allocated_mb"), scale=1024),
        _format_metric(inference.get("mean_ms")),
        _format_metric(inference.get("fps")),
    ]
    return header, " | ".join(values)


def summarize_coverage(measured: int, dataset_size: Optional[int],
                       requested: int) -> Dict[str, Any]:
    if dataset_size is None or dataset_size <= 0:
        return {
            "dataset_size": None,
            "measured_samples": int(measured),
            "coverage": None,
            "complete": False,
            "selection": "all_validation_samples" if requested == 0 else
            "first_n_validation_samples",
        }
    return {
        "dataset_size": int(dataset_size),
        "measured_samples": int(measured),
        "coverage": round(min(measured / dataset_size, 1.0), 6),
        "complete": measured >= dataset_size,
        "selection": "all_validation_samples" if requested == 0 else
        "first_n_validation_samples",
    }


def _to_plain(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _num_points(value: Any) -> int:
    if isinstance(value, (list, tuple)):
        return sum(_num_points(item) for item in value)
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    return 0


def _move_to_device(value: Any, device: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if hasattr(value, "to"):
        try:
            return value.to(device)
        except (TypeError, RuntimeError):
            return value
    return value


def _build_runner(config_path: str, checkpoint: Optional[str], device: str,
                  cfg_options: Optional[Mapping[str, Any]] = None) -> Any:
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint

    cfg = Config.fromfile(config_path)
    if cfg_options:
        cfg.merge_from_dict(dict(cfg_options))
    if "val_dataloader" not in cfg:
        raise RuntimeError("Profiling requires a val_dataloader in the config")
    for key in ("val_dataloader", "test_dataloader"):
        if key in cfg:
            cfg[key].batch_size = 1
            cfg[key].num_workers = 0
            cfg[key].persistent_workers = False
    cfg.launcher = "none"
    cfg.device = device
    cfg.resume = False
    cfg.load_from = None
    cfg.work_dir = os.path.join("./work_dirs", "profile")

    runner = Runner.from_cfg(cfg)
    runner.model.to(device)
    if checkpoint:
        load_checkpoint(runner.model, checkpoint, map_location="cpu")
    return runner


def _dataloader(runner: Any) -> Iterable[Any]:
    loop = getattr(runner, "val_loop", None)
    if loop is not None and getattr(loop, "dataloader", None) is not None:
        return loop.dataloader
    loader = getattr(runner, "val_dataloader", None)
    if loader is None:
        raise RuntimeError("Runner has no validation dataloader")
    return loader


def _prepare(model: Any, raw_batch: Any, device: Any) -> Dict[str, Any]:
    batch = _move_to_device(copy.deepcopy(raw_batch), device)
    return model.data_preprocessor(batch, training=False)


def validate_input_coordinates(model: Any,
                               prepared: Mapping[str, Any]) -> None:
    """Fail before CUDA indexing if projected coordinates exceed the grid."""
    backbone = getattr(model, "backbone", None)
    output_shape = getattr(backbone, "output_shape", None)
    if output_shape is None:
        return
    coordinates = (prepared.get("inputs", {}).get("voxels", {})
                   .get("coors"))
    if coordinates is None or coordinates.numel() == 0:
        return
    height, width = output_shape
    min_row = int(coordinates[:, 1].min().item())
    max_row = int(coordinates[:, 1].max().item())
    min_col = int(coordinates[:, 2].min().item())
    max_col = int(coordinates[:, 2].max().item())
    if min_row < 0 or max_row >= height or min_col < 0 or max_col >= width:
        raise RuntimeError(
            "Projected input coordinates are outside the backbone grid: "
            f"rows [{min_row}, {max_row}], cols [{min_col}, {max_col}], "
            f"grid {height}x{width}. Check that the data preprocessor's "
            "projection sensor/height/width match the model config.")


def _forward_prepared(model: Any, prepared: Mapping[str, Any]) -> Any:
    return model._forward(prepared["inputs"], prepared.get("data_samples"))


def _autocast(torch: Any, device: Any, enabled: bool) -> Any:
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _measure_inference(model: Any, raw_batches: Iterable[Any], device: Any,
                       warmup: int, repeat: int, amp: bool, max_samples: int,
                       torch: Any) -> Dict[str, Any]:
    model.eval()
    all_times = []
    point_counts = []
    peak_allocated = 0
    peak_reserved = 0
    called_modules = set()
    hook_handles = []
    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(raw_batches):
            if max_samples > 0 and batch_index >= max_samples:
                break
            if isinstance(raw_batch, Mapping):
                point_counts.append(
                    _num_points(raw_batch.get("inputs", {}).get("points", [])))
            prepared = _prepare(model, raw_batch, device)
            if batch_index == 0:
                if hasattr(model, "modules"):
                    # The profiler invokes ``model._forward`` directly.
                    called_modules.add(model)
                    hook_handles = [module.register_forward_pre_hook(
                        lambda current, _inputs: called_modules.add(current))
                        for module in model.modules()]
                with _autocast(torch, device, amp):
                    diagnostic_passes = 1 if hook_handles and warmup == 0 else 0
                    for warmup_index in range(warmup + diagnostic_passes):
                        _forward_prepared(model, prepared)
                        if warmup_index == 0:
                            for handle in hook_handles:
                                handle.remove()
                            hook_handles = []
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            times = []
            for _ in range(repeat):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                with _autocast(torch, device, amp):
                    _forward_prepared(model, prepared)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                times.append(time.perf_counter() - start)
            all_times.extend(times)
            if device.type == "cuda":
                peak_allocated = max(
                    peak_allocated, torch.cuda.max_memory_allocated(device))
                peak_reserved = max(
                    peak_reserved, torch.cuda.max_memory_reserved(device))
            del prepared

    if not all_times:
        raise RuntimeError(
            "Validation dataloader yielded no samples to measure; "
            "check the dataset path and --samples value.")
    result = summarize_times(all_times)
    result["peak_memory_allocated_mb"] = (
        peak_allocated / 2**20 if device.type == "cuda" else None)
    result["peak_memory_reserved_mb"] = (
        peak_reserved / 2**20 if device.type == "cuda" else None)
    result["measured_samples"] = len(point_counts)
    result["warmup"] = int(warmup)
    result["repeat_per_frame"] = int(repeat)
    result["timed_forward_calls"] = len(all_times)
    if point_counts:
        result["points_per_frame"] = {
            "mean": statistics.fmean(point_counts),
            "min": min(point_counts),
            "max": max(point_counts),
        }
    result["measurement"] = "network_forward_only_after_data_preprocessor"
    if called_modules:
        active_parameters = count_called_module_parameters(called_modules)
        result["inference_active_parameters"] = active_parameters["total"]
        result["inference_active_trainable_parameters"] = (
            active_parameters["trainable"])
    for handle in hook_handles:
        handle.remove()
    return result


def _measure_compute(model: Any, prepared: Mapping[str, Any],
                     torch: Any) -> Dict[str, Any]:
    class Wrapper(torch.nn.Module):
        def __init__(self, wrapped: Any, data_samples: Any):
            super().__init__()
            self.wrapped = wrapped
            self.data_samples = data_samples

        def forward(self, inputs: Any) -> Any:
            return self.wrapped._forward(inputs, self.data_samples)

    wrapper = Wrapper(model, prepared.get("data_samples"))
    inputs = prepared["inputs"]
    was_training = model.training
    model.eval()
    errors = []
    try:
        try:
            from fvcore.nn import FlopCountAnalysis

            analysis = FlopCountAnalysis(wrapper, (inputs,))
            flops = float(analysis.total())
            return {
                "status": "measured",
                "backend": "fvcore",
                "flops": flops,
                "macs": flops / 2.0,
                "flops_definition": "fvcore FLOPs",
                "unsupported_ops": _to_plain(analysis.unsupported_ops()),
            }
        except Exception as exc:
            errors.append(f"fvcore: {type(exc).__name__}: {exc}")
        try:
            from thop import profile

            macs, _ = profile(wrapper, inputs=(inputs,), verbose=False)
            macs = float(macs)
            return {
                "status": "measured",
                "backend": "thop",
                "macs": macs,
                "flops": 2.0 * macs,
                "flops_definition": "2 x MACs",
                "unsupported_ops": None,
                "warning": "thop may omit custom point-cloud, wavelet and Mamba operators",
                "errors": errors,
            }
        except Exception as exc:
            errors.append(f"thop: {type(exc).__name__}: {exc}")
    finally:
        model.train(was_training)
    return {
        "status": "unsupported",
        "backend": None,
        "warning": "No profiler completed; custom operators may be unsupported.",
        "errors": errors,
    }


def profile(args: argparse.Namespace) -> Dict[str, Any]:
    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {args.device!r} was requested, but CUDA is unavailable. "
            "Use --device cpu or install a CUDA-enabled PyTorch build.")
    runner = _build_runner(
        args.config, args.checkpoint, str(device),
        cfg_options=getattr(args, "cfg_options", None))
    model = runner.model
    val_loader = _dataloader(runner)
    try:
        dataset_size = len(val_loader.dataset)
    except (AttributeError, TypeError):
        dataset_size = None
    first_batch = next(iter(val_loader), None)
    if first_batch is None:
        raise RuntimeError("Validation dataloader returned no samples")
    prepared = _prepare(model, first_batch, device)
    validate_input_coordinates(model, prepared)
    parameters = count_parameters(model)
    parameters.update({
        "total_m": parameters["total"] / 1e6,
        "trainable_m": parameters["trainable"] / 1e6,
    })
    compute = _measure_compute(model, prepared, torch)
    compute["reference_sample"] = "first_validation_sample"
    compute["reference_points"] = _num_points(
        first_batch.get("inputs", {}).get("points", [])
        if isinstance(first_batch, Mapping) else [])
    inference = _measure_inference(
        model, val_loader, device, args.warmup, args.repeat, args.amp,
        args.samples, torch)
    if "inference_active_parameters" in inference:
        parameters.update({
            "inference_active": inference["inference_active_parameters"],
            "inference_active_trainable": (
                inference["inference_active_trainable_parameters"]),
            "inference_active_m": (
                inference["inference_active_parameters"] / 1e6),
            "inference_active_trainable_m": (
                inference["inference_active_trainable_parameters"] / 1e6),
        })
    result = {
        "config": os.path.abspath(args.config),
        "checkpoint": os.path.abspath(args.checkpoint)
        if args.checkpoint else None,
        "dataset_split": "val",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device)
        if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "runtime": runtime_metadata(torch),
        "amp": bool(args.amp),
        "validation_coverage": summarize_coverage(
            inference["measured_samples"], dataset_size, args.samples),
        "parameters": parameters,
        "compute": compute,
        "inference": inference,
        "notes": [
            "Inference latency/FPS exclude dataloader and data preprocessing.",
            "Params in the paper row count parameters owned by modules "
            "reached by the first validation sample, including direct "
            "parameters on called composite modules; total_m includes all "
            "registered model parameters.",
            "FLOPs/MACs may be incomplete for custom point-cloud operators.",
        ],
    }
    return _to_plain(result)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="MMEngine config file")
    parser.add_argument("--checkpoint", default=None, help="checkpoint to load")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--samples", type=int, default=0,
        help="validation samples to measure; 0 means the full split (default)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--out", default="profile_result.json")
    # Keep profiling aligned with an evaluation command that uses MMEngine
    # config overrides, without coupling this standalone tool to test.py.
    parser.add_argument(
        "--cfg-options", nargs="+", action=_ConfigOptionsAction,
        help="override config values using key=value pairs")
    args = parser.parse_args(argv)
    for name in ("samples", "warmup", "repeat"):
        if getattr(args, name) < 0 or (name == "repeat" and getattr(args, name) == 0):
            parser.error(
                f"--{name.replace('_', '-')} must be non-negative "
                "(repeat must be positive)")
    return args


def main() -> None:
    args = parse_args()
    result = profile(args)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    header, row = format_paper_metrics(result)
    print(header)
    print(row)
    coverage = result["validation_coverage"]
    if coverage["dataset_size"] is None:
        print("Validation coverage: dataset size unavailable, "
              f"measured={coverage['measured_samples']}")
    else:
        print("Validation coverage: "
              f"{coverage['measured_samples']}/{coverage['dataset_size']} "
              f"({coverage['coverage'] * 100:.2f}%), "
              f"complete={coverage['complete']}")
    print(f"Saved profiling result to {output}")


if __name__ == "__main__":
    main()
