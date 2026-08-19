#!/usr/bin/env python3
"""Render the illustrative base-rate impact of one cross-corpus FPR drift."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

SCHEMA = "synthid-detector-grid-report/v1"
COMPARISON_SCHEMA = "synthid-detector-score-family-comparison/v1"
DETECTOR = "human-eli5-lfqa-key-a"
POSITIVE = "qwen-key-a-unmatched"
NEGATIVE = "qwen-unwatermarked-unmatched"


def _text(x: int, y: int, css_class: str, value: str, anchor: str = "start") -> str:
    return (
        f'<text class="{css_class}" x="{x}" y="{y}" '
        f'text-anchor="{anchor}">{html.escape(value)}</text>'
    )


def _ppv(tpr: float, fpr: float, prevalence: float) -> float:
    return tpr * prevalence / (tpr * prevalence + fpr * (1 - prevalence))


def _rows(
    report_path: Path, prevalence: float, population: int
) -> list[dict[str, float | str]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") == SCHEMA:
        operating = report["detectors"][DETECTOR]["operating_points"]["200"]
        tpr = operating["cohorts"][POSITIVE]["positive_call_rate"]["0.01"]
        observed_fpr = operating["cohorts"][NEGATIVE]["positive_call_rate"]["0.01"]
    elif report.get("schema") == COMPARISON_SCHEMA:
        matches = [
            row
            for row in report["rows"]
            if row["scorer"] == "bayesian"
            and row["key"] == "key-a"
            and row["calibration_negative"] == "eli5-human-lfqa"
        ]
        if len(matches) != 1:
            raise ValueError("comparison report lacks the ELI5/Key-A Bayesian row")
        tpr = matches[0]["matching_key_unmatched_tpr"]
        observed_fpr = matches[0]["negative_fprs"][NEGATIVE]
    else:
        raise ValueError("unexpected detector report schema")
    positives = prevalence * population
    negatives = (1 - prevalence) * population
    return [
        {
            "label": "If FPR stayed at target",
            "fpr": 0.01,
            "tpr": tpr,
            "true_calls": tpr * positives,
            "false_calls": 0.01 * negatives,
            "ppv": _ppv(tpr, 0.01, prevalence),
        },
        {
            "label": "Observed cross-corpus test",
            "fpr": observed_fpr,
            "tpr": tpr,
            "true_calls": tpr * positives,
            "false_calls": observed_fpr * negatives,
            "ppv": _ppv(tpr, observed_fpr, prevalence),
        },
    ]


def render(
    report_path: Path, prevalence: float = 0.01, population: int = 10_000
) -> str:
    if not 0 < prevalence < 1 or population < 1:
        raise ValueError("invalid illustration prevalence or population")
    rows = _rows(report_path, prevalence, population)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="820" viewBox="0 0 1600 820" role="img" aria-labelledby="title desc">',
        '  <title id="title">SynthID: Cross-corpus FPR drift reduces positive predictive value</title>',
        '  <desc id="desc">At an illustrative one-percent prevalence, positive predictive value falls from 42.6 to 21.1 percent when false-positive rate rises from one to 2.78 percent.</desc>',
        '  <rect width="1600" height="820" fill="#FFFFFF"/>',
        """  <style>
    text { font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; fill: #172033; }
    .title { font-size: 44px; font-weight: 750; letter-spacing: -1px; }
    .subtitle { font-size: 22px; fill: #566176; }
    .head { font-size: 17px; font-weight: 750; fill: #445066; letter-spacing: .3px; }
    .row-main { font-size: 22px; font-weight: 700; }
    .value { font-size: 28px; font-weight: 760; }
    .ppv { font-size: 35px; font-weight: 800; }
    .note { font-size: 18px; fill: #667085; }
  </style>""",
        f"  {_text(100, 88, 'title', 'SynthID: Cross-corpus FPR drift reduces evidential value')}",
        f"  {_text(100, 134, 'subtitle', 'Illustrative 1% prevalence: 100 exact-key watermarked texts and 9,900 negatives per 10,000')}",
        '  <rect x="100" y="226" width="1400" height="370" rx="18" fill="#FFFFFF" stroke="#DDE3EC" stroke-width="2"/>',
        '  <path d="M100 244a18 18 0 0 1 18-18h1364a18 18 0 0 1 18 18v92H100z" fill="#F5F7FA"/>',
        f"  {_text(130, 282, 'head', 'SCENARIO')}",
    ]
    headers = (
        (650, "FPR"),
        (840, "TPR"),
        (1050, "TRUE POSITIVES"),
        (1260, "FALSE POSITIVES"),
        (1435, "PPV"),
    )
    for x, label in headers:
        lines.append(f"  {_text(x, 282, 'head', label, 'middle')}")
    for index, row in enumerate(rows):
        y = 336 + index * 130
        fill = "#EFF6FF" if index == 0 else "#FFF7ED"
        lines.append(
            f'  <rect x="101" y="{y}" width="1398" height="130" fill="{fill}"/>'
        )
        lines.append(f"  {_text(130, y + 76, 'row-main', str(row['label']))}")
        values = (
            (650, f"{100 * float(row['fpr']):.2f}%", "value"),
            (840, f"{100 * float(row['tpr']):.2f}%", "value"),
            (1050, f"{float(row['true_calls']):.0f}", "value"),
            (1260, f"{float(row['false_calls']):.0f}", "value"),
            (1435, f"{100 * float(row['ppv']):.1f}%", "ppv"),
        )
        for x, value, css in values:
            lines.append(f"  {_text(x, y + 78, css, value, 'middle')}")
    lines.extend(
        [
            f"  {_text(100, 658, 'note', 'Concrete case: Bayesian detector trained/calibrated with human ELI5 negatives, tested on unmatched Qwen negatives.')}",
            f"  {_text(100, 692, 'note', 'The matching-key TPR is 73.58%; the observed cross-corpus FPR is 2.78%. Counts are expectations, rounded to whole texts.')}",
            f"  {_text(100, 726, 'note', 'The 1% prevalence is an explicit illustration, not an estimate of prevalence in any deployment setting.')}",
            f"  {_text(100, 776, 'note', 'PPV = true positive calls / all positive calls. A detector result is not a verdict without a justified base rate.')}",
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prevalence", type=float, default=0.01)
    parser.add_argument("--population", type=int, default=10_000)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render(args.report, args.prevalence, args.population), encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()
