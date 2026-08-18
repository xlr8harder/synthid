# Reproduction release

The canonical project home is one small GitHub code repository. It links to
one generated dataset repository on the Hugging Face Hub and one Hub model
repository containing the family of trained detector variants; both Hub cards
link back to GitHub.

## Code repository

Stage the code at `https://github.com/xlr8harder/synthid`.

Ship:

- the installable `vllm_synthid` V1 logits-processor plugin;
- the Hugging Face conformance tests and auditable parity-report command;
- the exact Hugging Face-exported CUDA sampling table and manifest;
- the WildChat manifest and resumable generation tools;
- Bayesian detector training that loads the published Hub dataset directly;
- trained-detector scoring for either Hub splits or local JSONL; and
- concise compatibility, dataset, and reproduction documentation.

Do not ship rented-host credentials, private infrastructure state, raw API
request secrets, undisclosed deployment keys, or the large local `runs/` and
`artifacts/` trees. The latter remain provenance for the paper and release
curation rather than package contents.

## Dataset repository

The generated Hub dataset contains three configurations:

- `qwen_unwatermarked`;
- `qwen_synthid_key_a`; and
- `qwen_synthid_key_b`.

Each configuration exposes `matched_train`, `matched_validation`,
`matched_test`, `unmatched_train`, `unmatched_validation`, and
`unmatched_test`. Matched row IDs and sampling seeds align across all three
configurations. Every unmatched arm and split has a mutually disjoint prompt
set. The dataset card must link back to the cleaned source prompts at
<https://huggingface.co/datasets/xlr8harder/wildchat-filtered-rated-prompts>
and pin source revision
`96357ecb1ff1291aba8fb9d9d1bcbbf38651f08e`.

Sampler provenance is part of the dataset contract. The card and
`dataset-export.json` must state the effective temperature, top-k, top-p,
min-p, maximum generation length, model revision, native dtype, and sampling
table hash. Every row repeats the effective sampler profile in
`sampling_parameters` and keeps arm-specific public SynthID settings and key
commitments in `watermark_parameters`.

The code README and dataset card must link to one another at immutable release
revisions. The staged repository ID is
`xlr8harder/synthid-qwen3-4b-instruct-2507-wildchat`.

The primary release profile is `synthid-paper-t0.7-k100-p1.0`: temperature
0.7, top-k 100, top-p 1.0, min-p 0, native BF16, and a 4,096-token cap. The
complete Qwen-default top-k-20/top-p-0.8 corpus remains a separately named
ablation; it must not share the three primary configuration names in the same
Hub repository without adding an explicit sampler-profile namespace.

## Detector repository

Stage the detector family under
`xlr8harder/synthid-qwen3-4b-instruct-2507-detectors`. Keep independently
loadable model bundles in comparison-specific subfolders, beginning with
`same-model-matched/key-a` and `same-model-matched/key-b`. Future variants can
add `same-model-unmatched`, `human-negative`, `other-model-negative`, and
`mixed-negative` subfolders without conflating their training distributions.

The model card must report the complete comparison matrix and distinguish
watermark detection from model-versus-human classification. It should link the
dataset and code revisions, record the full key commitment and frozen sampling
table hash for every bundle, and document whether experiment-only keys have
been disclosed. Per-row score archives remain preserved locally and may be
published as analysis data; compact model bundles and split-specific reports
belong in the model repository.

The primary matrix uses one operating point per detector: select its threshold
at 1% FPR on that detector's declared training-negative validation split, then
apply the threshold unchanged to all test corpora. Each row names the negative
and positive training sources and the evaluation dataset. Matching-key rows
show true detection rate with `-` for FPR; all other rows show FPR with `-` for
true detection rate. Pairwise AUROC and separately calibrated comparisons are
useful secondary diagnostics, but they are not substitutes for this transfer
grid.

Later watermark-removal experiments should be published as derived dataset
configurations linked to immutable source row IDs, never by replacing the
original generated responses. Each derived row should identify the threat
model (white-box, detector-oracle, data-only surrogate, or blind text-only),
editor model and revision, edit policy, query budget if any, and detector
version. Keep removal code in benchmark form so detection change is always
reported together with semantic quality, edit rate, and task utility.

## Reproducibility and secret boundary

Exact detector reproduction requires the watermark `keys`, not merely a
trained classifier, commitment, or sampling-table seed. The two experiment-
only configurations are intentionally disclosed under
`reference/experiment-keys/`, retain their pre-generation commitments, and are
labelled unsuitable for deployment. Dataset rows still carry only opaque key
IDs and commitments rather than duplicating key material across 120,000 rows.

The frozen sampling table is not secret. It is generated directly by
`transformers.SynthIDTextWatermarkLogitsProcessor`, stored as little-endian
int64 values, and verified against SHA-256
`cb6af87dfb8414177e71cbc9c2790a771a8018ce1925916b160ab1b8f327dbad`.

## Current staging state

- The primary dataset export is complete: 120,000/120,000 rows and zero
  missing jobs at `exports/wildchat-qwen3-4b-three-arm-paper-sampling-v1/`.
- Six paper-profile detector variants and the fixed 200-token, 1%-validation-
  FPR transfer grid are staged at
  `exports/synthid-qwen3-4b-instruct-2507-detectors-release-v2/`.
- Detector staging validates the dataset completion state, sampler fields,
  frozen table hash, and both key commitments before copying any model bundle.
- Neither staged Hub artifact duplicates watermark key material. The two
  experiment-only keys are intentionally disclosed once in the code release.

## Remaining publication gates

1. Create the dataset and detector repositories, then pin their
   immutable revisions in all three repositories.
2. Replace mutable cross-repository links with immutable revisions after the
   first publication commits exist.

The pinned vLLM 0.18.1 container gate is complete. Its exact environment,
artifact hashes, parity bounds, and real-engine Qwen smoke are recorded in
`reference/container-validation-vllm-0.18.1.json`.

The three-arm assignment is frozen at
`artifacts/wildchat-qwen3-4b-three-arm-v1/`: 80,000 prompts, 120,000 full jobs,
and a balanced 12,000-job gate. Its exact hashes and queue contract are in
[WILDCHAT_THREE_ARM_DATASET.md](WILDCHAT_THREE_ARM_DATASET.md).
