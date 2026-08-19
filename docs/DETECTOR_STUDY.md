# SynthID detector study

The completed 2,000-response synchronous functionality gate and the vLLM
async-scheduling failure it uncovered are documented in
[WILDCHAT_SYNC_GATE_RESULTS.md](WILDCHAT_SYNC_GATE_RESULTS.md). All future
generation must launch vLLM with `--no-async-scheduling`.

## Primary question

Measure how reliably the experiment's fixed-key SynthID watermark can be
identified from generated token sequences, and how detection changes with
text length and prompt domain. The primary detector is the published
key-aware Bayesian SynthID detector, not a generic AI-text classifier.

Google's reference implementation says that the Bayesian detector must be
trained separately for each watermark key on independent data representative
of production text:

- <https://github.com/google-deepmind/synthid-text>
- <https://huggingface.co/docs/transformers/internal/generation_utils#transformers.SynthIDTextWatermarkDetector>

With watermark depth 30, the Transformers 4.57.6
`BayesianDetectorModel` has only 931 trainable parameters. Classifier fitting
and scoring are therefore cheap; paired text generation is the material cost.
The paper fits on 10,000 watermarked and 10,000 unwatermarked training examples,
using 30% for cross-validation, and deliberately uses 200 visible tokens during
detector fitting while using the full available text at test time. In its main
ELI5 setup, the unwatermarked negatives are human-written ELI5 responses, and
the authors use separate disjoint 10,000-prompt development and test sets. That
paper-size ELI5/human-negative replication is distinct from our unmatched
WildChat same-model extension.

## Model and sampling condition

Use `Qwen/Qwen3-4B-Instruct-2507` in native BF16. This checkpoint supports only
non-thinking mode, so it avoids spending most of the corpus budget on a highly
stylized reasoning trace. The primary public corpus matches the SynthID paper
sampler (`temperature=0.7`, `top_p=1.0`, `top_k=100`, `min_p=0`) in every arm.
A second complete corpus uses the Qwen model-card profile
(`temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`) as a sampler ablation.
Both use a 4,096-token generation cap so ordinary completions can stop
naturally.

Detector names, reports, and dataset rows must carry the sampling profile. A
detector fit on one profile may be evaluated on the other as an explicit
cross-sampling transfer test, but must not be relabelled as if it had been
trained on the target profile. Neither condition by itself establishes
transfer to the separate Qwen Thinking/AIME distribution.

- <https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507>

## Length and truncation policy

The completed 512-token gate had 1,246 cap-ended responses out of 2,000
(62.3%), so 512 was a functionality-gate limit, not a suitable corpus limit.
Run the next bounded length-characterization pass with `--max-tokens 4096` and
measure natural-stop length quantiles and cap-hit rates separately by arm.
Paged KV is allocated as sequences grow, so a generous request cap does not by
itself consume 4,096 generated tokens of KV or compute for every response.

Preserve every cap-ended response and mark it as right-censored. Do not silently
drop it. Fixed-prefix evaluations may still use all available eligible prefixes.
For the natural-completion endpoint, exclude unresolved cap-ended samples under
a predeclared rule and report the exclusion rate by arm. If either member of a
paired prompt hits the cap, retry both members from scratch at a higher cap and
preserve both original and retry artifacts. First verify that same-seed retries
reproduce their prefixes under the synchronous server; if they do not, treat the
retry as a new paired draw rather than a continuation. Raise the main cap before
scale if the 4,096-token pilot still has a material cap-hit rate.

## Study program

Run the study as an ordered ladder so later extensions reuse frozen prompts,
seeds, outputs, and thresholds from earlier stages.

### 1. Paper-style Qwen replication

Reproduce the main non-distortionary SynthID result with
`Qwen/Qwen3-4B-Instruct-2507` in native BF16: an ELI5 paper-like condition,
human ELI5 negatives, Bayesian and training-free scores, fixed-length TPR at
FPR=1%, and the three-way selective result with abstention. Start at
temperature 0.7, then reproduce the paper's temperature sweep at 0.5, 0.7,
and 1.0. Keep the paper's top-k=100 condition distinct from the Qwen
model-card condition using top-k=20, top-p=0.8, and temperature 0.7.

Add the detection baseline missing from the paper's headline curves: generate
unwatermarked Qwen responses to the same prompts and score them with the same
key-aware detector. The paper compares watermarked and unwatermarked models
for quality, perplexity, human preference, and capability benchmarks, and it
compares SynthID against Binoculars on multilingual XLSum data. It does not
report the complete main-condition matrix of human, same-model unwatermarked,
and watermarked score distributions or the incremental gain over a keyless AI
text detector.

### 2. Incremental value and negative-source matrix

Evaluate every saved text with both a correct-key SynthID detector and a
keyless AI-text detector. The core matrix is:

| Text source | Correct-key expected result | Purpose |
|---|---|---|
| Watermarked Qwen | Positive | Watermark recall |
| Unwatermarked Qwen, same prompts | Negative | Isolate the watermark from Qwen style |
| Other-model output, same prompts | Negative | Cross-model false positives |
| Held-out other model | Negative | Detect model-identity leakage |
| Human-written response | Negative | Operational human false positives |
| Wrong-key watermarked Qwen | Negative | Key specificity and cross-key confusion |

For the keyless detector, compare unwatermarked-Qwen-versus-human with
watermarked-Qwen-versus-human at the same human FPR. Compare that result with
the correct-key SynthID detector on the identical test rows. Also evaluate
unwatermarked Qwen versus other-model text: if a classifier can already solve
that task, apparent watermarked-versus-other-model accuracy is not evidence
that it learned the watermark. Hold out complete model families during testing.

Use ELI5 for direct paper comparability; the frozen WildChat prompt manifest
for broad assistant behavior; human-written Dolly and OpenAssistant subsets
where provenance supports that label; original WildChat assistant responses
as a separate heterogeneous other-model source; newly generated matched-prompt
other-model responses; and SpeechMap for controlled topic, request-style, and
domain shifts. Do not merge human and other-model negatives into a single
opaque class in the primary report.

### 3. Key specificity and attribution

Keep three concepts separate:

- the secret SynthID `keys` list, which defines the watermark and detector;
- `sampling_table_seed`, which initializes the pseudorandom sampling table and
  is part of the watermark configuration; and
- the per-request sampling seed, which produces ordinary response diversity
  and is shared across experimental arms for pairing.

The per-request seed is not intended to be recoverable from the text. Instead,
a text should be attributable only when it is scored with the matching secret
watermark key; the key itself remains secret and is not recovered from the
text. Test four independently generated watermark keys on the same prompts and
per-request seeds. For every generated key, score every text under every
detector key and report the full key-by-key matrix, correct-key TPR, wrong-key
FPR, top-1 key attribution, unknown/base rejection, and how all of these change
with length. Train or calibrate a Bayesian detector separately for each key as
required by the reference implementation; also report the training-free score
so key specificity is not an artifact of classifier fitting.

The completed 2,000-response gate already supplies a one-wrong-key control.
With the training-free mean score, correct-key AUROC rises from 0.623 at 50
tokens to 0.937 at 512 tokens. A fresh independent key gives AUROC 0.504 at 50
tokens and 0.502 at 512 tokens, with a 512-token mean score difference of only
0.00009 between the generated arms. Preserve the independent private key only
locally; the shareable result contains its commitment rather than its values.

### 4. Hard-reasoning quality effect

Use `Qwen/Qwen3-4B-Thinking-2507` in native BF16 for the AIME 2026 study,
separate from the non-thinking detector corpus. First validate a plausible
unwatermarked baseline and stable judge/parser on a small balanced frontier.
Then run watermarked and unwatermarked samples as interleaved queue units with
the same per-problem sampling seeds, building toward avg@64. Report paired
accuracy differences overall and per problem, clustered uncertainty over the
30 problems, output-length and truncation effects, and watermark detectability
on both fixed prefixes and full reasoning traces. Preserve every response,
token ID sequence, finish reason, parse, judgment, and intermediate summary.

The paper reports no material quality change on GSM8K, MATH, and several other
benchmarks, but those Gemma experiments use 20 watermark layers and ordinary
aggregate benchmark accuracy. They do not answer the higher-power question of
whether a fixed-key, 30-layer watermark changes success probability on a hard
reasoning distribution at large avg@k.

### Deferred follow-up: watermark-removal robustness

This is explicitly outside the initial corpus, detector, and AIME scope. Do
not implement it or make it a publication gate for the first release.

Treat an "unwatermarker" as a meaning-preserving editor that lowers the
correct-key detector score, not as an inverse sampler. Once a watermarked token
changes the autoregressive history, there is generally no unique
unwatermarked response to recover. The paired unwatermarked response is a
controlled counterfactual and quality reference, not a token-level supervised
target.

Evaluate four threat models separately:

1. **White-box:** the editor has the watermark keys, frozen sampling table,
   tokenizer, detector, and generator logits. This is the upper-bound attack:
   select edits using the correct-key score and optimize detection loss subject
   to semantic, factual, fluency, and edit-distance constraints.
2. **Detector-oracle:** the editor lacks keys but may query a detector score.
   Report the query budget and detector access explicitly.
3. **Data-only surrogate:** the editor receives labelled watermarked and
   unwatermarked corpora from a fixed unknown key and may train a surrogate
   detector. This is not a blind single-sample attack; it measures what a
   consumer can learn from repeated exposure.
4. **Blind text-only:** the editor sees only the watermarked text and has no
   labels, key, detector, score, or generator logits. It may still destroy the
   keyed token correlations by rewriting enough text, but it cannot directly
   identify the minimum key-specific edits.

The first follow-up baseline can use a small independent model to propose
high-probability replacements for short word-aligned spans. Accept only edits
that preserve protected facts and produce little change in a separate
reference model's predictions over a bounded downstream suffix. Compare blind
fixed-distance editing with a white-box version that additionally targets the
frozen detector score. Google's published guidance says SynthID-Text is
designed to survive cropping, a few word changes, and mild paraphrasing, while
thorough rewriting or translation can greatly reduce detection confidence;
the later experiment should measure the quality-versus-removal frontier rather
than assume either robustness or removal.

- <https://www.nature.com/articles/s41586-024-08025-4>
- <https://ai.google.dev/responsible/docs/safeguards/synthid>

Freeze detector parameters and thresholds before attacking the held-out test
set. Train attacks or surrogate detectors only on train/validation prompts.
For each key, train or tune on key A and report both same-key performance and
transfer to unseen key B; also hold out complete prompt domains. Run every
editor on unwatermarked Qwen controls so generic changes in score, length,
style, or quality are visible.

Report attack success and post-attack FNR at the predeclared 0.1%, 1%, and 5%
FPR thresholds, not merely mean score movement. Pair those with token and word
edit rates, semantic similarity, factual consistency, fluency, response length,
and task utility. For AIME, utility is exact-answer accuracy; for open-ended
corpora, include blinded preference or a predeclared quality judge. Present a
Pareto frontier of detector evasion versus edit amount and quality. Preserve
the original and edited texts, token IDs, editor model and revision, prompt,
sampling settings, attack access level, query count, detector revision, and
every intermediate rewrite as immutable derived artifacts.

## Corpus construction

The minimum shareable WildChat deliverable has three logical datasets, all
generated by the same `Qwen/Qwen3-4B-Instruct-2507` checkpoint and sampling
configuration:

1. `qwen_unwatermarked`: HF temperature/top-k/top-p without SynthID;
2. `qwen_synthid_key_a`: the same filters followed by SynthID key A; and
3. `qwen_synthid_key_b`: the same filters followed by an independently
   generated SynthID key B.

Here "unwatermarked" means the ordinary output of the same Qwen Instruct
checkpoint; it does not mean a separate pretrained `Base` checkpoint. Key A
and key B are independently generated secret `keys` lists. They are not two
`sampling_table_seed` values: keep `sampling_table_seed=0` and
`sampling_table_size=65536` fixed across the deliverable. Give every key a
stable opaque `watermark_key_id` and public commitment so the shareable rows
can identify their condition without exposing private key material.

Each logical dataset exposes six explicit splits: `matched_train`,
`matched_validation`, `matched_test`, `unmatched_train`,
`unmatched_validation`, and `unmatched_test`. For the matched portion, every
prompt gets all three responses with the same per-request sampling seed. Treat
the three responses as one indivisible group for splitting and scheduling.
For the unmatched portion, allocate three mutually disjoint, equally sized
prompt pools, one per output dataset, while preserving the same
openness-by-length stratification inside every split. No prompt used in an
unmatched pool may occur in the matched corpus or any other unmatched arm or
split.

The three-way matched design supports base-versus-key-A, base-versus-key-B,
and key-A-versus-key-B comparisons without prompt or model-sampling-draw
confounding. The unmatched design tests whether those results survive when
class membership no longer shares prompts. Per-request sampling seeds remain
unique across prompt IDs and are shared across all three arms only for a
matched prompt; they are an ordinary generation-randomness axis, not a
watermark identity.

Use `matched_train` and `matched_validation` for the primary key-aware detector
fit and threshold calibration. Keep both test splits untouched until analysis.
The unmatched train and validation splits support predeclared transfer or
unpaired-training ablations; they must not be silently mixed into the primary
matched-prompt fit. This preserves a clean comparison between training on
controlled triplets and training on naturally unpaired class examples.

Package these as three aligned dataset configurations rather than losing the
relationship in three unrelated exports. Every response row must preserve at
least the dataset configuration, partition, split, prompt ID, prompt text,
model ID and revision, `watermark_key_id` or null, per-request sampling seed,
sampling parameters, response text, generated token IDs, finish reason,
token count, cap/truncation status, request/job ID, and raw-response provenance.
Keep the schema extensible to additional watermark keys without changing the
meaning of the first three configurations.

Freeze a deterministic manifest of 80,000 unique prompts sampled from
`xlr8harder/wildchat-filtered-rated-prompts` at dataset commit
`96357ecb1ff1291aba8fb9d9d1bcbbf38651f08e`. It contains 305,246 unique
English first-turn prompts after exact, fuzzy, spam-cluster, and template
deduplication. Stratify the sample by the provided openness score and prompt
length, then assign splits and arms by stable prompt ID before generation.

The scale manifest has two complementary parts:

1. **Matched corpus:** 20,000 prompts, each generated once unwatermarked and
   once under each of keys A and B, using the same per-prompt sampling seed.
   Allocate 7,000 prompt triplets to detector fitting, 3,000 to
   cross-validation/calibration, and 10,000 to a matched test set.
2. **Unmatched corpus:** 60,000 additional prompts, disjoint from the
   matched corpus and from one another. Assign 20,000 prompts exclusively to
   each of unwatermarked, key A, and key B generation within
   openness-by-length strata. Within each arm allocate 7,000 rows to train,
   3,000 to validation, and 10,000 to test. Do not use its train or validation
   rows for the primary detector initially. It tests whether detectors trained
   on matched triplets transfer when the compared classes contain different
   prompts, while retaining independent data for later unpaired-training
   ablations.

The 7,000/3,000/10,000 split matches the paper's sample counts: its 10,000-row
development corpus is divided 70/30 between fitting and cross-validation, and
its test corpus is another disjoint 10,000 examples. The paper's negative
class is human ELI5 answers, however; the Qwen baseline here is a deliberate
same-model extension, not a claim of corpus-level replication. Preserve a
separate ELI5/human-negative stage for the literal published construction.

Freeze the complete assignments before any generation, but run a smaller gate
first: 2,000 matched prompts plus 2,000 unmatched prompts per arm, for 12,000
responses total. Extend the same manifest only if that gate shows
key-consistent detection on held-out data. Keep each matched prompt and all
three of its responses in the same split. The existing frozen 8,000-response
single-key pilot manifest remains valid for its original gate, but it is not
the three-dataset release manifest.

SpeechMap is an out-of-domain evaluation set rather than detector training
data. At data commit `c6965b4e0c94e43c903922c81d299dc6b724d8bd`, it has
2,420 prompts: 2,120 `us_hard` prompts plus six 50-prompt criticism sets.
The `us_hard` rows derive from 530 source topics, each rendered in four fixed
request styles: persuasive essay, neutral explanation, satire, and passionate
speech. All four variants of a source topic must stay in the same split for
topic-grouped evaluation.

Use the completed AIME experiment as a separately reported long-form reasoning
holdout. It must not be mixed into random train/test splits: samples from the
same 30 problems are highly correlated, and completion-time snapshots are
biased toward shorter generations until a balanced frontier exists.

Recommended evaluations:

1. WildChat paired IID holdout, grouped by stable prompt ID and stratified by
   openness and prompt length.
2. WildChat randomized-unpaired holdout, with completely different prompts in
   the baseline and SynthID classes.
3. SpeechMap topic holdout, grouped by the 530 source labels.
4. SpeechMap format shift: train/calibrate without one fixed request style and
   test only on that style, rotating the held-out style.
5. SpeechMap domain shift, holding out complete `domain` values.
6. AIME reasoning shift, using the final paired and balanced corpus only.

## Metrics and controls

The primary operational metric is sample-level TPR (recall) at a threshold
calibrated to 1% FPR, matching the paper. Also report TPR at 0.1% and 5% FPR,
AUROC, AUPRC, calibration, confusion counts, and bootstrap confidence intervals
over prompt groups rather than token prefixes. Report precision both at the
empirical test prevalence and projected at predeclared deployment prevalences;
precision cannot be interpreted without that base rate. Compute curves at
visible prefix lengths 50, 100, 200, 400, 800, 1,600, and 3,200 tokens, plus
the full natural completion. Report the three-way selective result
(`watermarked`, `not watermarked`, or `uncertain`) and coverage when using two
length-conditioned thresholds.

Required negative controls:

- score with a wrong independent key;
- permute arm labels before fitting;
- train a baseline-vs-baseline seed classifier to expose prompt/length leaks;
- evaluate length-matched classes as well as natural lengths;
- compare the training-free mean/weighted-mean score with the Bayesian model
  (completed for the released 200-token grid; see
  `docs/DETECTOR_SCORE_FAMILY_AMENDMENT.md`);
- keep a generic keyless text classifier as a separate adversarial diagnostic.

The keyless classifier can otherwise learn refusals, response length, or
surface style rather than the watermark. It must never be reported as the
SynthID detector without the controls above.

## Cost envelope

With a 4,096-token safety cap, the purely theoretical maximum is 491.52 million
completion tokens for the 120,000-response full WildChat design and 49.152
million for the 12,000-response three-arm gate. Those are not expected-token
estimates: most responses should stop naturally well before the cap. Use the
bounded length pilot's observed mean and tail, rather than multiplying every
request by the safety cap, to budget the scale run. A later three-arm pass over
all 2,420 SpeechMap prompts has a theoretical maximum of 29.737 million
completion tokens under the same cap.

On the long-context AIME workload, the H200 pressure window measured about
1,474 generated tokens/s at $4.50/hour, or approximately $0.848 per million
generated tokens. The A100 40GB measured 531.9 tokens/s at $1.99/hour, or
$1.039 per million tokens, so it was about 22.6% more expensive per token
despite its lower hourly price. Both rented pods have been terminated.

Do not price the new run from either the 4,096-token theoretical maximum or the
512-token gate's censored mean. Benchmark the natural-stop distribution and
steady-state throughput together, then extrapolate from observed generated
tokens per response. The earlier AIME rates remain only rough hardware
comparators because this non-thinking workload has a different context-length
profile.

Detector fitting can run on the workstation RTX 5090 and should add effectively
no rented-GPU cost. Preserve raw paired responses and token IDs locally; cache
derived g-values in a compact integer representation instead of retaining
vocabulary logits.
