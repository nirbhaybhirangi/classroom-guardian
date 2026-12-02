from types import SimpleNamespace

import pytest

from classroom_guardian.train import ONLINE_AUGMENT, build_train_args, evaluate, train


@pytest.fixture
def data_yaml(tmp_path):
    path = tmp_path / "data.yaml"
    path.write_text("names: {0: person}\n")
    return path


def test_build_train_args_defaults(data_yaml):
    args = build_train_args(data_yaml)
    assert args["data"] == str(data_yaml)
    assert args["imgsz"] == 640
    assert args["epochs"] == 50
    assert args["fliplr"] == 0.5
    assert "device" not in args


def test_build_train_args_without_online_augment_and_overrides(data_yaml):
    args = build_train_args(data_yaml, online_augment=False, device="0", lr0=0.005)
    assert args["device"] == "0"
    assert args["lr0"] == 0.005
    assert all(args[k] == 0.0 for k in ONLINE_AUGMENT if k != "close_mosaic")


def test_build_train_args_validation(tmp_path, data_yaml):
    with pytest.raises(FileNotFoundError):
        build_train_args(tmp_path / "missing.yaml")
    with pytest.raises(ValueError):
        build_train_args(data_yaml, epochs=0)


class FakeYOLO:
    """Records calls instead of training."""

    def __init__(self, model, save_dir):
        self.model = model
        self.trainer = SimpleNamespace(save_dir=save_dir)
        self.train_args = None

    def train(self, **kwargs):
        self.train_args = kwargs

    def val(self, **kwargs):
        self.val_args = kwargs
        return SimpleNamespace(box=SimpleNamespace(mp=0.5, mr=0.4, map50=0.3, map=0.2))


def test_train_calls_model_and_returns_best_weights(tmp_path, data_yaml):
    created = []

    def factory(model):
        created.append(FakeYOLO(model, tmp_path / "runs" / "guardian"))
        return created[-1]

    best = train(data_yaml, model="yolov8s.pt", model_factory=factory, epochs=3)
    assert best == tmp_path / "runs" / "guardian" / "weights" / "best.pt"
    assert created[0].model == "yolov8s.pt"
    assert created[0].train_args["epochs"] == 3


def test_evaluate_maps_metric_names(tmp_path, data_yaml):
    metrics = evaluate("best.pt", data_yaml, model_factory=lambda m: FakeYOLO(m, tmp_path))
    assert metrics == {"precision": 0.5, "recall": 0.4, "mAP50": 0.3, "mAP50-95": 0.2}
