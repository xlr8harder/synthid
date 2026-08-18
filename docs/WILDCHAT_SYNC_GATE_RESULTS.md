# WildChat synchronous SynthID gate

## Outcome

The vLLM SynthID sampler and key-aware Hugging Face Bayesian detector work
end-to-end when vLLM 0.18 is launched with `--no-async-scheduling`.

The valid gate contains 2,000 locally saved responses from
`Qwen/Qwen3-4B-Instruct-2507` in native BF16:

- 1,000 `base_filter` and 1,000 `sparse_support` responses;
- 992 responses from paired prompts and 1,008 from disjoint unpaired prompts;
- temperature 0.7, top-p 0.8, top-k 20, and a 512-token cap;
- 812,926 completion tokens, with mean length 406.463 tokens;
- 1,246 responses (62.3%) ended at the cap rather than a stop token: 641
  baseline and 605 watermarked;
- 79.331 seconds end to end, or 10,247 completion tokens/second.

The detector was fitted only on the paired training split and selected its L2
weight on the paired validation split. The different-prompt unpaired cohort
was not used for fitting.

| Visible tokens | Paired test AUROC | Unpaired test AUROC |
|---:|---:|---:|
| 50 | 0.666 | 0.632 |
| 100 | 0.739 | 0.747 |
| 200 | 0.847 | 0.849 |
| 400 | 0.949 | 0.934 |
| 512 | 0.970 | 0.950 |
| Full available sequence | 0.927 | 0.909 |

The 512-token paired-test cell contains 58 baseline and 59 watermarked
responses; the 512-token unpaired cell contains 326 and 293. These are a strong
functionality gate, not final confidence intervals or low-FPR estimates. The
frozen 8,000-response pilot should be completed before making calibrated
performance claims.

The reported values are AUROC, not classification accuracy. The cap-hit rate
also means that the gate must not be treated as a natural-completion length
distribution. Scale runs use a generous cap and report paper-aligned
sample-level TPR at fixed FPR in addition to ranking metrics.

## Independent-key negative control

The training-free mean detector was also recomputed with a fresh independent
30-layer key while leaving the saved responses unchanged:

| Visible tokens | Correct-key AUROC | Wrong-key AUROC |
|---:|---:|---:|
| 50 | 0.623 | 0.504 |
| 100 | 0.710 | 0.502 |
| 200 | 0.825 | 0.501 |
| 400 | 0.917 | 0.512 |
| 512 | 0.937 | 0.502 |

At 512 tokens, the correct-key mean-score separation is 0.01142; under the
wrong key it is 0.00009. This is evidence that the detector is reading the
keyed watermark rather than merely distinguishing generic Qwen surface style.
The complete per-response scores and public wrong-key commitment are under
`detector/key-specificity-v1/`; the independent private key remains in the
local ignored `artifacts/` tree with mode 0600.

## vLLM failure mode found

With async scheduling enabled, vLLM 0.18 puts a trailing `-1` placeholder in
the CPU-visible live output-token list. The actual most recent token is not
available to the custom processor in time for the next sample, so a stateful
n-gram watermark uses the wrong context. The server still returns plausible
text, probability-level unit parity still passes, and the watermark arm can
change outputs, but the standard detector sees chance performance.

The plugin now:

1. ignores trailing negative sampling placeholders defensively; and
2. rejects an async scheduler at startup with an instruction to use
   `--no-async-scheduling`.

The remote contract suite passed 13 tests after this change. The corrected
online gate then moved held-out detection from chance to the AUROCs above.

## Preserved artifacts

- Valid gate: `runs/wildchat-qwen4b-instruct-sync-smoke-v1/`
- Detector report: `runs/wildchat-qwen4b-instruct-sync-smoke-v1/detector/bayesian-final/report.json`
- Per-response scores: `runs/wildchat-qwen4b-instruct-sync-smoke-v1/detector/bayesian-final/scores.jsonl`
- Model: `runs/wildchat-qwen4b-instruct-sync-smoke-v1/detector/bayesian-final/model/`
- Remote environment and diagnostic server logs:
  `runs/wildchat-qwen4b-instruct-sync-smoke-v1/provenance/server/`
- Pre-fix 8,000-response reproduction:
  `runs/wildchat-qwen4b-instruct-pilot-v1/`
- Intermediate 5,252-response reproduction:
  `runs/wildchat-qwen4b-instruct-pilot-fixed-v1/`

Both invalid run trees contain a prominent `INVALID_RUN.md`. No run tree
contains the experiment key sequence. The configuration was private during
data collection and is now disclosed under `reference/experiment-keys/` for
reproduction. The original mode-0600 artifact is not copied into run archives;
only its public commitment appears there.

## Cost

Prime Intellect billed $2.8358 for the entire H200 pod from 10:06:07 to
10:42:14 UTC. That includes provisioning, both invalid diagnostic runs,
restarts, the corrected gate, and debugging. The corrected 2,000-response gate
itself occupied about 79 seconds after server startup.
