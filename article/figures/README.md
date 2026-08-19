# Article figures

White-background publication graphics for the SynthID article. Each figure is
provided as editable SVG and a rendered PNG. Percentages displayed in the
figures are rounded from the source reports below.

## 01 — Detection by evaluated length

Source reports:

- `exports/synthid-qwen3-4b-instruct-2507-detectors-paper-sampling-v1/same-model-matched/key-a/evaluation-summary.json`
- `exports/synthid-qwen3-4b-instruct-2507-detectors-paper-sampling-v1/same-model-matched/key-b/evaluation-summary.json`

The figure uses the matching-key, matched-prompt test cohort at operating
points calibrated against an unwatermarked validation set to target 1% FPR.

## 02 — Sampling factorial

Source report:

- `runs/wildchat-qwen3-4b-three-arm-paper-sampling-aggregate-v1/detector-grid/cross-sampling-factorial-v1/report-200.json`

The figure uses `common_pairs` and `tpr_at_0.01` for the 797 prompt pairs that
were eligible in every sampler cell. One frozen Key-A detector and threshold
are used across all four settings.

## 03 — Quality benchmarks

Source reports:

- `runs/aime2026-qwen3-4b-thinking-key-a-paper-sampling-k16-v1/reports/final-score.json`
- `runs/ifbench-qwen3-4b-instruct-paper-sampling-k64-v1/reports/FINAL.md`

The displayed AIME scores come from the final replay through the MathArena
parser pinned at commit `a11194deff8c67a232974a383795e8a2776b4c6f`, saved as
`reports/matharena-final-score.json`. This reference-sampler run was avg@16.
The earlier top-k 20/top-p 0.95 campaign separately completed avg@64 and is
reported in `docs/AIME_RESULTS.md`. IFBench stopped at k=16 under its
precommitted precision gate; the directory name reflects the possible k=64
extension.

## 04 — Blind rephrase removal

Source report:

- `runs/blind-rephrase-qwen3-4b-paper-sampling-matched-test-v1/analysis/detector-summary.json`

The source and rewritten rates use each arm's matching frozen detector at 200
tokens. Confidence intervals are Wilson 95% intervals. The attack cohort used
only a token-length acceptance gate, so the figure explicitly avoids claiming
independently judged semantic equivalence.

## 05 — Cross-corpus false-positive rates

Source report:

- `exports/synthid-qwen3-4b-instruct-2507-detectors-release-v2/detector-grid-report.json`
- published as [`detector-grid-report.json`](https://huggingface.co/xlr8harder/synthid-qwen3-4b-instruct-2507-detectors/blob/v1.0/detector-grid-report.json)

The figure applies each detector's frozen threshold, calibrated to target 1%
FPR on its declared validation-negative corpus, to six held-out negative test
corpora at 200 visible tokens. “Wrong key” means Key-B text for Key-A
detectors and Key-A text for Key-B detectors. The cells contain 2,103–8,267
eligible texts each. The maximum rate is 2.78%, for the Key-A detector trained
against human ELI5 when evaluated on unmatched unwatermarked Qwen responses.

Regenerate the SVG from the release grid with:

```bash
python scripts/render_cross_corpus_fpr_figure.py \
  --report exports/synthid-qwen3-4b-instruct-2507-detectors-release-v2/detector-grid-report.json \
  --output article/figures/05-cross-corpus-fpr.svg
```

## 06 — Detector score families

Source reports:

- `exports/synthid-qwen3-4b-instruct-2507-detectors-release-v2/detector-grid-report.json`
- `reference/results/detector-score-family-amendment-v1/training-free-report.json`
- joined analysis: `reference/results/detector-score-family-amendment-v1/score-family-comparison-report.json`

The figure compares the learned Bayesian detector used by the initial release
with Google's official training-free weighted mean and the simple mean. TPR is
measured on the matching-key matched-prompt test set. Maximum FPR is the largest
rate across the same six held-out negative corpora used by Figure 05. All
thresholds are separately calibrated to target 1% validation FPR.

Regenerate with:

```bash
python scripts/render_detector_score_family_figure.py \
  --report reference/results/detector-score-family-amendment-v1/score-family-comparison-report.json \
  --output article/figures/06-detector-score-families.svg
```

## 07 — Positive predictive value illustration

Source report:

- `reference/results/detector-score-family-amendment-v1/score-family-comparison-report.json`

This is an explicit base-rate illustration, not a deployment prevalence claim.
It combines the ELI5-calibrated Key-A Bayesian detector's 73.58% matching-key
TPR with its observed 2.78% FPR on unmatched unwatermarked Qwen at an assumed
1% prevalence. The comparison row holds TPR fixed and asks what the positive
predictive value would be if FPR remained at the nominal 1% target.

Regenerate with:

```bash
python scripts/render_ppv_illustration.py \
  --report reference/results/detector-score-family-amendment-v1/score-family-comparison-report.json \
  --output article/figures/07-ppv-illustration.svg
```
