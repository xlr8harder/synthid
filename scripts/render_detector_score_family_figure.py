#!/usr/bin/env python3
"""Render the Bayesian/weighted-mean/simple-mean comparison table."""

from __future__ import annotations

import argparse
import html
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

SCHEMA = "synthid-detector-score-family-comparison/v1"
CALIBRATIONS = (
    ("qwen-unwatermarked-matched", "Unwatermarked Qwen"),
    ("eli5-human-lfqa", "Human ELI5"),
    ("wildchat-original", "Original WildChat"),
)
SCORERS = (
    ("bayesian", "BAYESIAN", "LEARNED"),
    ("weighted_mean", "WEIGHTED MEAN", "NO TRAINING"),
    ("mean", "SIMPLE MEAN", "NO TRAINING"),
)


def _text(x: int, y: int, css_class: str, value: str, anchor: str = "start") -> str:
    return (
        f'<text class="{css_class}" x="{x}" y="{y}" '
        f'text-anchor="{anchor}">{html.escape(value)}</text>'
    )


def _interpolate(
    start: tuple[int, int, int], end: tuple[int, int, int], fraction: float
) -> tuple[int, int, int]:
    return tuple(
        round(left + (right - left) * fraction)
        for left, right in zip(start, end, strict=True)
    )


def _fpr_color(rate_percent: float) -> str:
    anchors = (
        (0.0, (239, 246, 255)),
        (1.0, (219, 234, 254)),
        (1.5, (254, 243, 199)),
        (3.0, (254, 194, 154)),
    )
    bounded = min(3.0, max(0.0, rate_percent))
    for (left_value, left_color), (right_value, right_color) in pairwise(anchors):
        if bounded <= right_value:
            fraction = (bounded - left_value) / (right_value - left_value)
            red, green, blue = _interpolate(left_color, right_color, fraction)
            return f"#{red:02X}{green:02X}{blue:02X}"
    raise AssertionError("uncovered color value")


def _matrix(report_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected score-family report schema")
    contract = report.get("contract", {})
    if (
        contract.get("prefix_tokens") != 200
        or contract.get("validation_target_fpr") != 0.01
    ):
        raise ValueError("figure requires the 200-token/1%-FPR comparison")
    indexed = {
        (row["calibration_negative"], row["key"], row["scorer"]): row
        for row in report["rows"]
    }
    matrix = []
    for calibration, label in CALIBRATIONS:
        for key in ("key-a", "key-b"):
            cells = []
            for scorer, _, _ in SCORERS:
                row = indexed.get((calibration, key, scorer))
                if row is None:
                    raise ValueError(f"missing {calibration}/{key}/{scorer}")
                cells.append(
                    {
                        "scorer": scorer,
                        "tpr": 100 * row["matching_key_matched_tpr"],
                        "max_fpr": 100 * row["maximum_negative_fpr"],
                        "max_cohort": row["maximum_negative_fpr_cohort"],
                    }
                )
            matrix.append(
                {"calibration": calibration, "label": label, "key": key, "cells": cells}
            )
    return matrix


def render(report_path: Path) -> str:
    matrix = _matrix(report_path)
    grid_x = 420
    grid_y = 360
    group_width = 360
    subcell_width = 180
    row_height = 92
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1140" viewBox="0 0 1600 1140" role="img" aria-labelledby="title desc">',
        '  <title id="title">SynthID: Score choice changes cross-corpus calibration</title>',
        '  <desc id="desc">A graphical table comparing Bayesian, weighted-mean, and simple-mean detection and worst false-positive rates.</desc>',
        '  <rect width="1600" height="1140" fill="#FFFFFF"/>',
        """  <style>
    text { font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; fill: #172033; }
    .title { font-size: 44px; font-weight: 750; letter-spacing: -1px; }
    .subtitle { font-size: 22px; fill: #566176; }
    .head { font-size: 18px; font-weight: 750; fill: #445066; letter-spacing: .3px; }
    .head-sub { font-size: 15px; font-weight: 650; fill: #667085; letter-spacing: .35px; }
    .row-main { font-size: 21px; font-weight: 700; }
    .row-sub { font-size: 18px; fill: #667085; }
    .value { font-size: 25px; font-weight: 760; }
    .note { font-size: 18px; fill: #667085; }
    .legend { font-size: 17px; fill: #667085; }
  </style>""",
        f"  {_text(100, 88, 'title', 'SynthID: Score choice changes cross-corpus calibration')}",
        f"  {_text(100, 134, 'subtitle', 'Matching-key TPR and worst held-out FPR at 200 tokens; every threshold targets 1% validation FPR')}",
        '  <rect x="100" y="226" width="1400" height="686" rx="18" fill="#FFFFFF" stroke="#DDE3EC" stroke-width="2"/>',
        '  <path d="M100 244a18 18 0 0 1 18-18h1364a18 18 0 0 1 18 18v116H100z" fill="#F5F7FA"/>',
        f"  {_text(130, 270, 'head', 'THRESHOLD CALIBRATION')}",
        f"  {_text(130, 296, 'head', 'NEGATIVE + KEY')}",
    ]
    for index, (_, label, detail) in enumerate(SCORERS):
        center = grid_x + index * group_width + group_width // 2
        lines.append(f"  {_text(center, 265, 'head', label, 'middle')}")
        lines.append(f"  {_text(center, 291, 'head-sub', detail, 'middle')}")
        lines.append(
            f"  {_text(center - 90, 329, 'head-sub', 'MATCHED TPR', 'middle')}"
        )
        lines.append(
            f"  {_text(center + 90, 329, 'head-sub', 'MAX TEST FPR', 'middle')}"
        )
    lines.extend(
        [
            f'  <line x1="100" y1="{grid_y}" x2="1500" y2="{grid_y}" stroke="#DDE3EC" stroke-width="2"/>',
            f'  <line x1="{grid_x}" y1="226" x2="{grid_x}" y2="912" stroke="#DDE3EC" stroke-width="2"/>',
        ]
    )
    for row_index, row in enumerate(matrix):
        y = grid_y + row_index * row_height
        fill = "#FFFFFF" if row_index % 2 == 0 else "#FAFBFC"
        lines.append(
            f'  <rect x="101" y="{y + 1}" width="318" height="{row_height - 1}" fill="{fill}"/>'
        )
        lines.append(f"  {_text(130, y + 39, 'row-main', row['label'])}")
        key_label = f"detector {row['key'].replace('-', ' ').title()}"
        lines.append(f"  {_text(130, y + 68, 'row-sub', key_label)}")
        for group_index, cell in enumerate(row["cells"]):
            x = grid_x + group_index * group_width
            lines.append(
                f'  <rect x="{x + 1}" y="{y + 1}" width="{subcell_width - 2}" height="{row_height - 2}" fill="#F0FDF4"/>'
            )
            lines.append(
                f'  <rect x="{x + subcell_width + 1}" y="{y + 1}" width="{subcell_width - 2}" height="{row_height - 2}" fill="{_fpr_color(cell["max_fpr"])}"/>'
            )
            lines.append(
                f"  {_text(x + 90, y + 58, 'value', format(cell['tpr'], '.1f') + '%', 'middle')}"
            )
            lines.append(
                f"  {_text(x + 270, y + 58, 'value', format(cell['max_fpr'], '.2f') + '%', 'middle')}"
            )
            lines.append(
                f'  <line x1="{x + subcell_width}" y1="{y}" x2="{x + subcell_width}" y2="{y + row_height}" stroke="#E5E9F0"/>'
            )
        if row_index < len(matrix) - 1:
            width = 3 if row_index in {1, 3} else 1
            color = "#CBD3DF" if width == 3 else "#E5E9F0"
            lines.append(
                f'  <line x1="100" y1="{y + row_height}" x2="1500" y2="{y + row_height}" stroke="{color}" stroke-width="{width}"/>'
            )
    lines.extend(
        [
            f"  {_text(100, 968, 'note', 'TPR uses the matching-key matched-prompt test set. Max FPR is the largest rate across the same six negative test corpora.')}",
            f"  {_text(100, 1002, 'note', 'The Bayesian scorer is the Nature paper’s default learned detector; weighted mean is Google’s official training-free control.')}",
            f"  {_text(100, 1036, 'note', 'The largest observed Bayesian drift (2.78%) is 1.82% with weighted mean, with no lower Key-A TPR in that row.')}",
            f"  {_text(100, 1092, 'legend', 'Green cells: true-positive rate. Blue-to-orange cells: maximum false-positive rate (target = 1%).')}",
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(args.report), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
