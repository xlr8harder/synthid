# Detector score-family amendment

The initial release evaluated six learned Bayesian SynthID detectors. That was
consistent with the Nature paper: it proposes mean, weighted-mean,
frequentist, and Bayesian scoring functions, and says that its SynthID
experiments use the Bayesian scorer unless otherwise noted. The initial
release nevertheless omitted an important control from Google's public
reference implementation: the training-free weighted mean.

This amendment evaluates the Bayesian detector, Google's official weighted
mean, and the simple unweighted mean on exactly the same 200-token cohort
grid.

## Evaluation contract

- The generation corpus, experiment keys, frozen sampling table, token IDs,
  30 watermark layers, and one-sequence repeated-context mask are unchanged.
- Each score is computed over the first 200 visible tokens. Texts shorter than
  200 tokens are ineligible.
- A threshold is selected only from the declared negative validation split,
  using NumPy's `higher` empirical 99th percentile and the strict decision
  rule `score > threshold`.
- The threshold remains frozen across the matching-key positive tests and all
  six negative test corpora.
- Each key is calibrated separately against unwatermarked Qwen, human ELI5,
  and original WildChat negatives. This yields six operating points per score
  family.
- Fixed-threshold rate intervals are Wilson 95% intervals. A second 2,000-draw
  percentile bootstrap resamples both the calibration and test empirical
  distributions to expose threshold uncertainty.

The eligible validation-negative counts are 2,474 for unwatermarked Qwen,
631 for human ELI5, and 1,983 for original WildChat. The small ELI5 count makes
its empirical 99th-percentile threshold particularly uncertain.

Google's default weighted-mean score uses layer weights that decrease linearly
from 10 to 1 and then normalizes them to sum to the watermark depth. The simple
mean weights every layer equally. Neither score is trained.

## Results

The table reports matching-key matched-prompt TPR and the maximum FPR observed
across the same six held-out negative corpora. Every threshold targets 1% FPR
on its own validation-negative corpus.

| Calibration negative | Key | Bayesian TPR / max FPR | Weighted mean TPR / max FPR | Simple mean TPR / max FPR |
|---|---|---:|---:|---:|
| Unwatermarked Qwen | A | 71.1% / 1.28% | 72.6% / 1.33% | 62.8% / 1.23% |
| Unwatermarked Qwen | B | 67.5% / 0.95% | 69.8% / 1.03% | 60.5% / 1.13% |
| Human ELI5 | A | 74.7% / 2.78% | 74.8% / 1.82% | 68.8% / 2.12% |
| Human ELI5 | B | 70.5% / 1.82% | 67.5% / 0.77% | 60.6% / 1.14% |
| Original WildChat | A | 68.0% / 1.50% | 71.0% / 1.08% | 61.9% / 1.12% |
| Original WildChat | B | 69.3% / 1.27% | 70.4% / 1.15% | 61.2% / 1.20% |

The weighted mean retained essentially the same overall TPR range as the
Bayesian detector (67.5–74.8% versus 67.5–74.7%), whereas the simple mean was
consistently weaker.

The strongest Bayesian drift was the ELI5-calibrated Key-A detector on
unmatched unwatermarked Qwen. Its held-out ELI5 FPR was 1.38%, but its Qwen
FPR was 2.78%. The mean Bayesian score moved by 0.155 ELI5-test standard
deviations. With the weighted mean, the corresponding observed rates were
1.57% and 1.82%, and the mean-score movement was 0.039 standard deviations.
This supports the hypothesis that part of the large drift came from the
learned detector's sensitivity to model/domain features, rather than only from
the underlying g-values.

That comparison is not definitive by itself. When calibration uncertainty is
included, the 95% bootstrap interval for the 2.78% Bayesian rate is
1.26–3.91%, and the interval for the 1.82% weighted-mean rate is 0.99–3.23%.
The intervals overlap substantially. The weighted mean also has slightly
higher maximum FPR in the two same-model rows. The appropriate conclusion is
therefore narrower: the learned Bayesian score can amplify cross-domain score
shift, while the training-free statistics still retain ordinary finite-sample
and distribution-dependent calibration error.

## Evidential value and base rates

The ELI5-calibrated Key-A Bayesian detector obtained 73.58% TPR on unmatched
matching-key Qwen and 2.78% FPR on unmatched unwatermarked Qwen. At an
explicitly illustrative 1% prevalence, those rates imply 74 true-positive
calls and 275 false-positive calls per 10,000 texts, for a positive predictive
value of 21.1%. If the FPR had remained at 1%, the same TPR would imply a PPV
of 42.6%.

The 1% prevalence is not a deployment estimate. It demonstrates why a binary
detector result cannot be interpreted without a justified prior prevalence
and a calibration set representative of the actual negative population.

## Reproduction and raw outputs

The implementation is in:

- `src/vllm_synthid/detector_scores.py`
- `scripts/run_training_free_detector_grid.py`
- `scripts/analyze_detector_score_families.py`

The weighted-mean formula is pinned to Google DeepMind's reference source at
commit `addb4a158143c7c6851a1308f78b89fceed59683`. A direct randomized
17×196×30 comparison against that JAX implementation had zero maximum absolute
error for the simple mean and `5.96e-8` for the weighted mean. The parity
record is included with the compact results. The Hugging Face detector
repository contains the full training-free report, operating-point table,
score-family comparison, 41 MB of per-sample raw mean scores, and the original
117 MB of per-sample Bayesian scores under `analysis/`. The compact reports and tables are also
versioned in
[`reference/results/detector-score-family-amendment-v1/`](../reference/results/detector-score-family-amendment-v1/).

The publication graphics are
[`06-detector-score-families`](../article/figures/06-detector-score-families.svg)
and [`07-ppv-illustration`](../article/figures/07-ppv-illustration.svg).
