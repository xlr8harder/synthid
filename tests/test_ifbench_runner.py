import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_ifbench import _load_prompts, _seed  # noqa: E402


def _row(key: int) -> dict:
    return {
        "key": str(key),
        "prompt": f"prompt {key}",
        "instruction_id_list": ["count:keywords"],
        "kwargs": [{"keyword": "x"}],
    }


def test_load_prompts_requires_complete_ordered_ifbench_file(tmp_path: Path) -> None:
    path = tmp_path / "IFBench_test.jsonl"
    path.write_text(
        "".join(json.dumps(_row(index)) + "\n" for index in range(300)),
        encoding="utf-8",
    )
    rows = _load_prompts(path)
    assert len(rows) == 300
    assert rows[0]["key"] == "0"
    assert rows[-1]["key"] == "299"


def test_ifbench_seeds_are_paired_between_arms() -> None:
    assert _seed("17", 4, "base", "salt", True) == _seed(
        "17", 4, "synthid", "salt", True
    )
    assert _seed("17", 4, "base", "salt", False) != _seed(
        "17", 4, "synthid", "salt", False
    )


def test_sample_zero_seed_and_job_id_remain_backward_compatible() -> None:
    from run_ifbench import _job_id

    assert _job_id("17", 0, "base") == "ifb-017-base"
    assert _job_id("17", 3, "synthid") == "ifb-017-s00003-synthid"
    legacy = _seed("17", 0, "base", "salt", True)
    expected = int.from_bytes(
        __import__("hashlib").blake2s(b"salt:17:", digest_size=4).digest(), "big"
    )
    assert legacy == expected
