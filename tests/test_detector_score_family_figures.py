from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load(name: str):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_ppv_formula_uses_prevalence() -> None:
    module = _load("render_ppv_illustration")
    assert module._ppv(0.7, 0.01, 0.01) == pytest.approx(0.4142011834)
    assert module._ppv(0.7, 0.03, 0.01) == pytest.approx(0.1907356948)


def test_fpr_color_marks_target_and_drift_differently() -> None:
    module = _load("render_detector_score_family_figure")
    assert module._fpr_color(1.0) == "#DBEAFE"
    assert module._fpr_color(3.0) == "#FEC29A"
