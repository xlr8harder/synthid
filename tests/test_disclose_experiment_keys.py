from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

_SCRIPT = Path(__file__).parents[1] / "scripts" / "disclose_experiment_keys.py"
_SPEC = importlib.util.spec_from_file_location("disclose_experiment_keys", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def test_disclosed_key_preserves_and_verifies_commitment(tmp_path: Path) -> None:
    config = {
        "ngram_len": 5,
        "keys": [11, 23, 37],
        "sampling_table_size": 65536,
        "sampling_table_seed": 0,
        "context_history_size": 1024,
        "skip_first_ngram_calls": False,
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 1.0,
        "implementation": "sparse_support",
    }
    commitment = hashlib.sha256(_MODULE._canonical(config)).hexdigest()
    source = tmp_path / "private.json"
    source.write_text(
        json.dumps(
            {
                "schema": "synthid-watermark-config/v1",
                "created_at": "2026-08-18T00:00:00Z",
                "config": config,
                "commitment": {"algorithm": "sha256", "value": commitment},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "public.json"
    report = _MODULE.disclose(source, output, "key_a")
    public = json.loads(output.read_text(encoding="utf-8"))
    assert public["config"] == config
    assert public["commitment"]["value"] == commitment
    assert public["disclosure"]["status"] == "public"
    assert report["key_depth"] == 3
