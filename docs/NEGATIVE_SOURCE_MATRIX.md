# Detector negative-source matrix

The key-aware Bayesian detector should not be evaluated against one opaque
"not watermarked" class. This study keeps same-model output, other-model
output, and human writing separate so that watermark evidence is not confused
with model or domain recognition.

## Frozen sources

### Original WildChat assistant responses

`artifacts/negative-sources/wildchat-original-matched-v1` contains 20,000
original assistant responses recovered from
`allenai/WildChat-4.8M` revision
`c827c6df8fcf008219ffaffa4d1dd77491099367`. Its 7,000/3,000/10,000 split is
exactly aligned by conversation hash with the matched Qwen train, validation,
and test prompts.

All 20,000 source IDs were recovered. Of their prompts, 16,280 match the
generation prompt byte-for-byte and 3,720 match after stripping only boundary
whitespace. The archive contains 35 duplicate rows among these IDs; all have
identical prompt and response text. The retained source is a heterogeneous
mixture of OpenAI model versions and is therefore an **other-model** negative,
not human writing.

### ELI5 human answers

The exploratory `artifacts/negative-sources/eli5-human-v1` corpus used a
flattened `sentence-transformers/eli5` pair mirror. Its answer selection does
not reproduce the original LFQA schema, so neither that corpus nor detectors
trained on it are paper-replication results. Preserve them only as an
explicitly labelled exploratory control.

The release ELI5 corpus instead uses `dhmeltzer/ELI5_embedded` revision
`10e0eefb97093bfe59099a7d2f7380e96ca99d43`, an exact-schema mirror of the
now-defunct `eli5/LFQA_reddit` source. It restricts selection to the historical
`test_eli5` split and uses `answers.text[0]`, the canonical highest-scored
human answer: the original LFQA builder sorts answers by score before emitting
the list. A deterministic selection creates a 10,000-row development cohort,
split 7,000/3,000 for fitting and validation, and a disjoint 10,000-row test
cohort. The paper did not publish its exact cohort IDs or selection seed, so
this reproduces the documented construction but cannot claim exact row parity.

The exact-schema mirror contains 306,958 ELI5 questions. Under the pinned Qwen
tokenizer, 65,223 canonical answers have at least 200 tokens; the historical
`test_eli5` split contains 24,512 questions, of which 5,168 have at least 200.
The paper first formed its 10,000-response development and test cohorts, then
for a fixed-length result selected responses longer than the requested length
and truncated those responses exactly. Our evaluation follows the same rule
and reports the eligible count for every prefix. The source card does not
declare a license; keep the frozen text local unless redistribution is cleared.

Both corpora retain complete text and token IDs. They do not silently truncate
long responses. Detector fitting still exposes at most the predeclared first
200 tokens, while reports preserve eligible counts for every evaluated prefix.

## Comparison contract

Train one detector for each `(watermark key, negative source)` pair. For each
trained detector, score the same held-out cohorts:

| Cohort comparison | Interpretation |
|---|---|
| source negative vs matching-key Qwen | Combined source and watermark separation |
| source negative vs unwatermarked Qwen | Separation available without watermarking |
| unwatermarked Qwen vs matching-key Qwen | Incremental key-specific watermark signal |
| source negative vs wrong-key Qwen | Cross-key/source false-positive control |
| unwatermarked Qwen vs wrong-key Qwen | Wrong-key control |
| wrong-key Qwen vs matching-key Qwen | Key specificity |

Thresholds are calibrated only on the declared validation negative. Test rows
remain untouched until scoring. Reports include AUROC and TPR at empirical
0.1%, 1%, and 5% validation FPR thresholds, plus per-row scores.

The primary release result is the fixed-operating-point grid produced by
`scripts/run_detector_grid.py`. Each detector selects one threshold from its
own training-negative validation split. That threshold is then frozen while
the detector scores every held-out cohort. Matching-key Qwen cohorts report
true detection rate and `-` for false-positive rate; every other cohort,
including unwatermarked Qwen, the other SynthID key, human ELI5, and original
WildChat responses, reports false-positive rate and `-` for true detection
rate. This prevents cross-corpus results from being made artificially
comparable by recalibrating a new threshold for every test source.
The release grid scores fixed prefixes at 50, 100, 200, and 400 visible tokens;
it preserves the complete source text and token IDs but does not spend compute
on an uncontrolled variable-length `full` score.

The local comparison specs are under `artifacts/detector-comparisons/`; private
key material remains outside the release allowlist. The canonical transfer-grid
spec is `artifacts/detector-grid/release-v1.json`.

## Dolly and OpenAssistant assessment

`databricks/databricks-dolly-15k` is the cleaner next human control. It has
15,011 employee-written instruction/response records with explicit non-AI
collection guidance and a CC BY-SA 3.0 license. It cannot supply a disjoint
7,000/3,000/10,000 experiment: a useful no-duplication allocation is
7,000 train, 3,000 validation, and 5,000 test. Only 7,229 responses contain at
least 200 characters, so token-prefix eligibility must be reported.

`OpenAssistant/oasst1` has more messages but much less independent prompt
support. At pinned revision `fdf72ae0827c1cda404aff25b6603abec9e3399b`, a
strict English, non-synthetic, reviewed, non-deleted filter yields 23,073
assistant messages but only 3,492 conversation trees; 7,835 are rank-zero
answers. Any split must be grouped by complete conversation tree. This makes
OpenAssistant useful as a correlated conversational stress test, not a second
20,000-independent-prompt paper-style training corpus.

Run Dolly next if another trained human-negative detector is useful. Use
OpenAssistant primarily as a held-out transfer set, with tree-grouped splits,
rather than inflating its sample size with sibling replies.
