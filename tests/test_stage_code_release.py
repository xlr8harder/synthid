from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "scripts" / "stage_code_release.py"
_SPEC = importlib.util.spec_from_file_location("stage_code_release", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _fixture(tmp_path: Path) -> Path:
    tmp_path.mkdir()
    for name in _MODULE.ROOT_FILES:
        (tmp_path / name).write_text(f"public {name}\n", encoding="utf-8")
    for directory in _MODULE.PUBLIC_DIRECTORIES:
        path = tmp_path / directory / "public.txt"
        path.parent.mkdir()
        path.write_text("public\n", encoding="utf-8")
    return tmp_path


def test_stage_public_tree_and_excludes_follow_up(tmp_path: Path) -> None:
    root = _fixture(tmp_path / "root")
    follow_up = root / "scripts" / "run_blind_rephrase.py"
    follow_up.write_text("not in initial release\n", encoding="utf-8")
    private = tmp_path / "private.json"
    private.write_text(json.dumps({"keys": [123, 456, 789]}), encoding="utf-8")

    output = tmp_path / "release"
    manifest = _MODULE.stage(root, output, [private])
    assert manifest["publication_ready"] is False
    assert not (output / "scripts" / "run_blind_rephrase.py").exists()
    assert (output / "release-manifest.json").is_file()


def test_stage_rejects_exact_experiment_key(tmp_path: Path) -> None:
    root = _fixture(tmp_path / "root")
    (root / "src" / "leak.py").write_text("KEYS = [123, 456, 789]\n", encoding="utf-8")
    private = tmp_path / "private.json"
    private.write_text(json.dumps({"keys": [123, 456, 789]}), encoding="utf-8")

    try:
        _MODULE.stage(root, tmp_path / "release", [private])
    except ValueError as error:
        assert "key material" in str(error)
    else:
        raise AssertionError("expected exact private key material to be rejected")


def test_stage_allows_key_only_in_approved_disclosure_file(tmp_path: Path) -> None:
    root = _fixture(tmp_path / "root")
    private = tmp_path / "private.json"
    private.write_text(json.dumps({"keys": [123, 456, 789]}), encoding="utf-8")
    disclosed = root / "reference" / "key.json"
    disclosed.write_text(json.dumps({"keys": [123, 456, 789]}), encoding="utf-8")

    manifest = _MODULE.stage(root, tmp_path / "release", [private], [disclosed])
    assert manifest["experiment_keys_disclosed"] is True
    assert manifest["disclosed_key_files"] == ["reference/key.json"]
