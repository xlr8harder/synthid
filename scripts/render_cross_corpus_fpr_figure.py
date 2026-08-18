#!/usr/bin/env python3
"""Render the article's cross-corpus false-positive-rate heatmap."""

from __future__ import annotations

import argparse
import html
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

DETECTORS = (
    ("same-model-matched-key-a", "Unwatermarked Qwen", "Key A", "key-b"),
    ("same-model-matched-key-b", "Unwatermarked Qwen", "Key B", "key-a"),
    ("human-eli5-lfqa-key-a", "Human ELI5", "Key A", "key-b"),
    ("human-eli5-lfqa-key-b", "Human ELI5", "Key B", "key-a"),
    ("other-model-wildchat-key-a", "Original WildChat", "Key A", "key-b"),
    ("other-model-wildchat-key-b", "Original WildChat", "Key B", "key-a"),
)

COLUMNS = (
    ("Base Qwen", "matched", "qwen-unwatermarked-matched"),
    ("Base Qwen", "unmatched", "qwen-unwatermarked-unmatched"),
    ("Wrong key", "matched", None),
    ("Wrong key", "unmatched", None),
    ("Human", "ELI5", "eli5-human-lfqa"),
    ("Other models", "WildChat", "wildchat-original"),
)


def _interpolate(
    start: tuple[int, int, int], end: tuple[int, int, int], fraction: float
) -> tuple[int, int, int]:
    return tuple(
        round(left + (right - left) * fraction)
        for left, right in zip(start, end, strict=True)
    )


def _cell_color(rate_percent: float) -> str:
    """Map 0--3% to blue near target and orange under upward drift."""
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
    raise AssertionError("bounded value was not covered by the color anchors")


def _load_matrix(report_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    contract = report.get("table_contract", {})
    if contract.get("prefix_tokens") != 200:
        raise ValueError("figure requires the 200-token detector grid")
    if contract.get("validation_target_fpr") != 0.01:
        raise ValueError("figure requires the 1%-validation-FPR detector grid")

    indexed = {
        (row["detector"], row["evaluation_dataset"]): row
        for row in report["table_rows"]
    }
    matrix: list[dict[str, Any]] = []
    for detector, negative, key, wrong_key in DETECTORS:
        cells = []
        for _, split, fixed_cohort in COLUMNS:
            cohort = fixed_cohort
            if cohort is None:
                cohort = f"qwen-{wrong_key}-{split}"
            row = indexed.get((detector, cohort))
            if row is None or row.get("false_positive_rate") is None:
                raise ValueError(f"missing FPR row for {detector}/{cohort}")
            cells.append(
                {
                    "cohort": cohort,
                    "count": row["test_rows"],
                    "rate_percent": 100 * row["false_positive_rate"],
                }
            )
        matrix.append(
            {
                "detector": detector,
                "negative": negative,
                "key": key,
                "cells": cells,
            }
        )
    return matrix


def _text(x: int, y: int, css_class: str, value: str, anchor: str = "start") -> str:
    return (
        f'<text class="{css_class}" x="{x}" y="{y}" '
        f'text-anchor="{anchor}">{html.escape(value)}</text>'
    )


def render(report_path: Path) -> str:
    matrix = _load_matrix(report_path)
    maximum = max(cell["rate_percent"] for row in matrix for cell in row["cells"])
    if not 2.7 < maximum < 2.9:
        raise ValueError(f"unexpected maximum cross-corpus FPR: {maximum}")

    grid_x = 420
    grid_y = 350
    cell_width = 180
    cell_height = 92
    lines = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1140" '
            'viewBox="0 0 1600 1140" role="img" aria-labelledby="title desc">'
        ),
        '  <title id="title">SynthID: False-positive rates drift across corpora</title>',
        (
            '  <desc id="desc">A six-by-six heatmap of held-out false-positive rates. '
            'The highest rate is 2.78 percent after thresholds were calibrated to one percent.</desc>'
        ),
        '  <rect width="1600" height="1140" fill="#FFFFFF"/>',
        """  <defs>
    <linearGradient id="legend" x1="0" x2="1" y1="0" y2="0">
      <stop offset="0%" stop-color="#EFF6FF"/>
      <stop offset="33.333%" stop-color="#DBEAFE"/>
      <stop offset="50%" stop-color="#FEF3C7"/>
      <stop offset="100%" stop-color="#FEC29A"/>
    </linearGradient>
  </defs>""",
        """  <style>
    text { font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; fill: #172033; }
    .title { font-size: 46px; font-weight: 750; letter-spacing: -1px; }
    .subtitle { font-size: 23px; fill: #566176; }
    .head { font-size: 18px; font-weight: 700; fill: #445066; letter-spacing: .25px; }
    .row-main { font-size: 21px; font-weight: 700; }
    .row-sub { font-size: 18px; fill: #667085; }
    .value { font-size: 27px; font-weight: 760; }
    .note { font-size: 18px; fill: #667085; }
    .legend { font-size: 17px; fill: #667085; }
  </style>""",
        "",
        f"  {_text(100, 92, 'title', 'SynthID: False-positive rates drift across corpora')}",
        f"  {_text(100, 138, 'subtitle', 'Held-out rates reach 2.78% after thresholds were calibrated to 1% on each detector’s validation negative')}",
        "",
        '  <rect x="100" y="230" width="1400" height="672" rx="18" fill="#FFFFFF" stroke="#DDE3EC" stroke-width="2"/>',
        '  <path d="M100 248a18 18 0 0 1 18-18h1364a18 18 0 0 1 18 18v102H100z" fill="#F5F7FA"/>',
        f"  {_text(130, 268, 'head', 'DETECTOR')}",
        f"  {_text(130, 294, 'head', 'TRAINING NEGATIVE')}",
        f"  {_text(130, 320, 'head', '+ WATERMARK KEY')}",
    ]

    for index, (first_line, second_line, _) in enumerate(COLUMNS):
        center = grid_x + index * cell_width + cell_width // 2
        lines.append(f"  {_text(center, 286, 'head', first_line.upper(), 'middle')}")
        lines.append(f"  {_text(center, 316, 'head', second_line.upper(), 'middle')}")

    lines.extend(
        [
            f'  <line x1="100" y1="{grid_y}" x2="1500" y2="{grid_y}" stroke="#DDE3EC" stroke-width="2"/>',
            f'  <line x1="{grid_x}" y1="230" x2="{grid_x}" y2="902" stroke="#DDE3EC" stroke-width="2"/>',
        ]
    )

    for row_index, row in enumerate(matrix):
        y = grid_y + row_index * cell_height
        fill = "#FFFFFF" if row_index % 2 == 0 else "#FAFBFC"
        lines.append(
            f'  <rect x="101" y="{y + 1}" width="318" height="{cell_height - 1}" fill="{fill}"/>'
        )
        lines.append(f"  {_text(130, y + 39, 'row-main', row['negative'])}")
        key_label = f"detector {row['key']}"
        lines.append(f"  {_text(130, y + 67, 'row-sub', key_label)}")
        for column_index, cell in enumerate(row["cells"]):
            x = grid_x + column_index * cell_width
            color = _cell_color(cell["rate_percent"])
            lines.append(
                f'  <rect x="{x + 1}" y="{y + 1}" width="{cell_width - 2}" '
                f'height="{cell_height - 2}" fill="{color}"/>'
            )
            rate_label = f"{cell['rate_percent']:.2f}%"
            value = _text(
                x + cell_width // 2,
                y + 57,
                "value",
                rate_label,
                "middle",
            )
            lines.append(f"  {value}")
        if row_index < len(matrix) - 1:
            width = 3 if row_index in {1, 3} else 1
            color = "#CBD3DF" if width == 3 else "#E5E9F0"
            lines.append(
                f'  <line x1="100" y1="{y + cell_height}" x2="1500" '
                f'y2="{y + cell_height}" stroke="{color}" stroke-width="{width}"/>'
            )

    lines.extend(
        [
            '  <rect x="420" y="962" width="600" height="24" rx="6" fill="url(#legend)" stroke="#D7DEE8"/>',
            f"  {_text(420, 1016, 'legend', '0%')}",
            f"  {_text(620, 1016, 'legend', '1%', 'middle')}",
            f"  {_text(820, 1016, 'legend', '2%', 'middle')}",
            f"  {_text(1020, 1016, 'legend', '3%', 'end')}",
            f"  {_text(1055, 981, 'note', 'FALSE-POSITIVE RATE')}",
            f"  {_text(100, 1064, 'note', 'Wrong key means Key B text for Key-A detectors and Key A text for Key-B detectors.')}",
            f"  {_text(100, 1096, 'note', 'Held-out tests use 200 visible tokens; N = 2,103–8,267 eligible texts per cell. Thresholds remain frozen across columns.')}",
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
