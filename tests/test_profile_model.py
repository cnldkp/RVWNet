import sys
from pathlib import Path
from contextlib import nullcontext
from types import ModuleType
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.profile_model as profile_model

from tools.profile_model import (
    count_parameters,
    count_inference_parameters,
    validate_input_coordinates,
    format_paper_metrics,
    _measure_compute,
    _measure_inference,
    parse_args,
    summarize_coverage,
    summarize_times,
    runtime_metadata,
)


class _Parameter:
    def __init__(self, size, trainable):
        self.size = size
        self.requires_grad = trainable

    def numel(self):
        return self.size


class _Model:
    def parameters(self):
        return [_Parameter(7, True), _Parameter(3, False)]


class _TensorLike:
    shape = (2, 4)

    def to(self, device):
        return self


class _FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


class _InferenceModel:
    def __init__(self):
        self.calls = []

    def eval(self):
        return self

    def data_preprocessor(self, batch, training=False):
        return {"inputs": {"ready": True}, "data_samples": ["sample"]}

    def _forward(self, inputs, data_samples):
        self.calls.append((inputs, data_samples))
        return None


class _ProfilerModel:
    training = True

    def eval(self):
        self.training = False

    def train(self, mode):
        self.training = mode
        return self

    def _forward(self, inputs, data_samples):
        return None


def test_project_root_is_explicit_for_config_custom_imports():
    assert profile_model.PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert str(profile_model.PROJECT_ROOT) in sys.path


def test_count_parameters_reports_total_and_trainable_counts():
    assert count_parameters(_Model()) == {"total": 10, "trainable": 7}


def test_count_inference_parameters_excludes_uninvoked_modules():
    torch = pytest.importorskip("torch")

    class PartialModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.used = torch.nn.Linear(3, 2)
            self.unused = torch.nn.Linear(3, 5)

        def _forward(self, inputs, data_samples=None):
            return self.used(inputs)

    model = PartialModel()
    result = count_inference_parameters(
        model, {"inputs": torch.ones(1, 3), "data_samples": None})

    assert result["total"] == sum(p.numel() for p in model.used.parameters())
    assert result["trainable"] == result["total"]


def test_count_called_module_parameters_includes_active_composite_parameters():
    class Module:
        def __init__(self, parameters=(), children=()):
            self._parameters = list(parameters)
            self._children = list(children)

        def children(self):
            return iter(self._children)

        def parameters(self, recurse=False):
            return iter(self._parameters)

    child = Module([_Parameter(5, True)])
    model = Module([_Parameter(4, True)], [child])
    called = {model, child}

    result = profile_model.count_called_module_parameters(called)

    assert result["total"] == 9


def test_validate_input_coordinates_explains_projection_shape_mismatch():
    torch = pytest.importorskip("torch")
    model = SimpleNamespace(backbone=SimpleNamespace(output_shape=(32, 544)))
    prepared = {
        "inputs": {"voxels": {"coors": torch.tensor([[0, 31, 543],
                                                        [0, 63, 10]])}}
    }

    with pytest.raises(RuntimeError, match="rows \\[31, 63\\].*32x544"):
        validate_input_coordinates(model, prepared)


def test_summarize_times_reports_mean_and_fps():
    result = summarize_times([0.01, 0.03])

    assert result["mean_ms"] == 20.0
    assert result["std_ms"] == 10.0
    assert result["p50_ms"] == 20.0
    assert result["p95_ms"] == 29.0
    assert result["fps"] == 50.0
    assert result["num_measurements"] == 2


def test_runtime_metadata_records_thread_environment(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    fake_torch = SimpleNamespace(
        get_num_threads=lambda: 1,
        get_num_interop_threads=lambda: 1,
    )

    assert runtime_metadata(fake_torch) == {
        "omp_num_threads": "1",
        "mkl_num_threads": "1",
        "torch_num_threads": 1,
        "torch_num_interop_threads": 1,
    }


def test_format_paper_metrics_uses_six_rvwnet_columns():
    result = {
        "parameters": {"total_m": 3.5, "inference_active_m": 1.25},
        "compute": {"macs": 2e9, "flops": 4e9},
        "inference": {"peak_memory_allocated_mb": 512, "mean_ms": 20, "fps": 50},
    }

    header, row = format_paper_metrics(result)

    assert header == (
        "Params (M) | MACs (G) | FLOPs (G) | Peak Mem (GB) | "
        "Latency (ms) | FPS"
    )
    assert row == "1.250 | 2.000 | 4.000 | 0.500 | 20.000 | 50.000"


def test_format_paper_metrics_marks_unavailable_values():
    header, row = format_paper_metrics({})

    assert "Params (M)" in header
    assert row == "N/A | N/A | N/A | N/A | N/A | N/A"


def test_summarize_coverage_reports_prefix_and_complete_split():
    partial = summarize_coverage(measured=25, dataset_size=100, requested=25)
    complete = summarize_coverage(measured=100, dataset_size=100, requested=0)

    assert partial["coverage"] == 0.25
    assert partial["complete"] is False
    assert partial["selection"] == "first_n_validation_samples"
    assert complete["complete"] is True
    assert complete["selection"] == "all_validation_samples"


def test_summarize_coverage_handles_unknown_dataset_size():
    result = summarize_coverage(measured=4, dataset_size=None, requested=0)

    assert result["coverage"] is None
    assert result["complete"] is False
    assert result["measured_samples"] == 4


def test_measure_inference_times_preprocessed_forward_only():
    model = _InferenceModel()
    batch = {"inputs": {"points": _TensorLike()}}
    device = SimpleNamespace(type="cpu")

    result = _measure_inference(
        model, [batch], device, warmup=0, repeat=2, amp=False,
        max_samples=0, torch=_FakeTorch)

    assert model.calls == [({"ready": True}, ["sample"])] * 2
    assert result["measured_samples"] == 1
    assert result["timed_forward_calls"] == 2
    assert result["peak_memory_allocated_mb"] is None
    assert result["warmup"] == 0
    assert result["measurement"] == "network_forward_only_after_data_preprocessor"


def test_measure_inference_fails_when_validation_loader_is_empty():
    with pytest.raises(RuntimeError, match="yielded no samples"):
        _measure_inference(
            _InferenceModel(), [], SimpleNamespace(type="cpu"), warmup=0,
            repeat=1, amp=False, max_samples=0, torch=_FakeTorch)


def test_measure_compute_keeps_profiling_when_optional_backends_are_missing():
    fake_torch = SimpleNamespace(nn=SimpleNamespace(Module=object))
    model = _ProfilerModel()

    result = _measure_compute(
        model, {"inputs": {}, "data_samples": None}, fake_torch)

    assert result["status"] in {"measured", "unsupported"}
    if result["status"] == "unsupported":
        assert len(result["errors"]) == 2
    assert model.training is True


def test_thop_fallback_preserves_fvcore_failure_details(monkeypatch):
    fvcore = ModuleType("fvcore")
    fvcore.__path__ = []
    fvcore_nn = ModuleType("fvcore.nn")

    class BrokenFlopCountAnalysis:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("unsupported model operator")

    fvcore_nn.FlopCountAnalysis = BrokenFlopCountAnalysis
    thop = ModuleType("thop")
    thop.profile = lambda *args, **kwargs: (120.0, {})
    monkeypatch.setitem(sys.modules, "fvcore", fvcore)
    monkeypatch.setitem(sys.modules, "fvcore.nn", fvcore_nn)
    monkeypatch.setitem(sys.modules, "thop", thop)

    result = _measure_compute(
        _ProfilerModel(), {"inputs": {}, "data_samples": None},
        SimpleNamespace(nn=SimpleNamespace(Module=object)))

    assert result["backend"] == "thop"
    assert result["macs"] == 120.0
    assert result["unsupported_ops"] is None
    assert result["errors"] == [
        "fvcore: RuntimeError: unsupported model operator"]


def test_parse_args_defaults_to_full_validation_split():
    args = parse_args(["config.py"])

    assert args.samples == 0
    assert args.device == "cuda:0"
    assert args.warmup == 20
    assert args.repeat == 1
    assert args.out == "profile_result.json"
    assert args.cfg_options is None


def test_parse_args_accepts_evaluation_config_overrides():
    args = parse_args([
        "config.py", "--cfg-options", "model.backbone.foo=1", "work_dir=run"
    ])

    assert args.cfg_options == {
        "model.backbone.foo": 1,
        "work_dir": "run",
    }


@pytest.mark.parametrize(
    "option,value",
    [("--samples", "-1"), ("--warmup", "-1"), ("--repeat", "0"), ("--repeat", "-1")],
)
def test_parse_args_rejects_invalid_measurement_counts(option, value):
    with pytest.raises(SystemExit):
        parse_args(["config.py", option, value])
