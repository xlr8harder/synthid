# WildChat three-arm Qwen dataset

## Frozen source and assignment

The v2 manifest at `artifacts/wildchat-qwen3-4b-three-arm-v1/` freezes the
release-corpus assignment. It selects 80,000 unique prompts from
`xlr8harder/wildchat-filtered-rated-prompts` revision
`96357ecb1ff1291aba8fb9d9d1bcbbf38651f08e`. The local source has 305,246 rows
and SHA-256
`5cbcc71fdb393103468192a97f771d829a62c39673cbe1bb832b45c05165647b`.

The prompt assignment is sampler-neutral and has been used for two complete
generation profiles. The public primary profile, named
`synthid-paper-t0.7-k100-p1.0`, pins:

- model `Qwen/Qwen3-4B-Instruct-2507` at revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`;
- native BF16 weights and BF16 KV through `--kv-cache-dtype auto`;
- a 4,096-token completion cap;
- temperature 0.7, top-k 100, top-p 1.0, and min-p 0 inside the plugin;
- the CUDA Hugging Face sampling table with SHA-256
  `cb6af87dfb8414177e71cbc9c2790a771a8018ce1925916b160ab1b8f327dbad`;
  and
- key-A and key-B full-configuration commitments
  `05d5dc446fd1e3203ce429abefd346ef12f1095223d4a4dd0bea911c95d49148`
  and `cd97b2f6dfc3f878103fb97738ef828b95b7e107f905e571a784598da4d7805d`.

The earlier comparison profile, `qwen-default-t0.7-k20-p0.8`, uses the same
prompt assignment and experiment keys with top-k 20 and top-p 0.8. Because a
commitment covers the complete configuration, its public commitments differ:
`1c4ba910d32e23c43f657a7b83d480fb589dde44c261272c1c8d958405a778bd`
and `d485a96c4fc73002822ed9e96b2e04ba9db057a21bdcc9fd8e9bd19c060ecc2f`.
Never identify a corpus using only `key_a` or `key_b`; the sampling profile and
full commitment are both required.

The shareable manifests and exports contain no private key material. The two
private key lists remain separate local mode-0600 inputs to generation.

## Counts and queue shape

The full work queue has 120,000 independent requests: 40,000 for each of
`qwen_unwatermarked`, `qwen_synthid_key_a`, and `qwen_synthid_key_b`.
Every configuration has exactly:

- 7,000 `matched_train`, 3,000 `matched_validation`, and 10,000 `matched_test`;
- 7,000 `unmatched_train`, 3,000 `unmatched_validation`, and 10,000
  `unmatched_test`.

Matched prompts occur in all three configurations with the same request seed.
Unmatched prompts occur in exactly one configuration and one split. Request
seeds are unique across prompt IDs. Queue units contain three jobs: either one
matched prompt across all configurations or three disjoint unmatched prompts,
one per configuration. The configuration order rotates within each unit.
Thus the client submits a continuous, arm-balanced work queue rather than
three monolithic batches.

The gate queue selects 2,000 matched prompts and 2,000 unmatched prompts per
configuration, producing 12,000 requests. Its per-configuration splits are
700/300/1,000 for both matched and unmatched partitions.

The 7,000/3,000/10,000 allocation matches the paper's sample counts: a
10,000-example development corpus divided 70/30 between fitting and
cross-validation, plus a separate disjoint 10,000-example test corpus. It does
not by itself reproduce the paper's ELI5 data construction, whose negatives
are human-written ELI5 answers. This WildChat/Qwen corpus instead supplies the
previously missing same-model unwatermarked baseline under paper-shaped split
sizes; an ELI5/human-negative replication remains a separate corpus stage.

Frozen artifact hashes:

| Artifact | Rows | SHA-256 |
|---|---:|---|
| `prompts.jsonl` | 80,000 | `e77f1d72f6c2371c83236c4289a54d274c1b147f8953df602ed31809722690f7` |
| `jobs.jsonl` | 120,000 | `4ff09f79c6b86ea2ffb8f34aec1463549cae7e7a3a2a5aace0a3d02a1647a778` |
| `pilot-jobs.jsonl` | 12,000 | `74c516e36837b09238f9e461aec2f4319bd8c335d91c723e7e7478038bdf1baa` |

## Run and resume

Run vLLM on the rented host and expose only its loopback port through an SSH
local forward. Run the queue client on this workstation so every successful
response and failed attempt is saved locally:

```bash
uv run --extra eval python scripts/run_wildchat_three_arm.py \
  --jobs artifacts/wildchat-qwen3-4b-three-arm-v1/pilot-jobs.jsonl \
  --manifest-meta artifacts/wildchat-qwen3-4b-three-arm-v1/manifest.json \
  --run-dir runs/wildchat-qwen3-4b-three-arm-gate-v1 \
  --key-a-watermark-config artifacts/wildchat-watermark-private.json \
  --key-a-commitment artifacts/wildchat-watermark-commitment.json \
  --key-b-watermark-config artifacts/wildchat-wrong-key-private.json \
  --key-b-commitment artifacts/wildchat-wrong-key-commitment.json \
  --base-url http://127.0.0.1:8000 \
  --max-in-flight 512
```

A restart with the same command validates every existing response and queues
only missing stable job IDs. `--max-units N` limits a tuning invocation to the
first `N` complete three-job queue units; an interruption may naturally leave
a partially completed unit, which the next invocation fills.

For multiple backends, assign each local run directory a deterministic shard
of complete queue units. Four workers use `--shard-count 4` and distinct
`--shard-index` values from 0 through 3. Each shard stays exactly balanced
across the three arms and can be restarted independently.

Progress files report per-configuration completions and generated tokens per
second. Periodically score the immutable partial responses with each key:

```bash
uv run --extra detector python scripts/score_synthid_mean.py \
  --run-dir runs/wildchat-qwen3-4b-three-arm-gate-v1 \
  --watermark-config artifacts/wildchat-watermark-private.json \
  --prefix-lengths 50 100 200 400 800 1600 3200 \
  --device cuda \
  --output runs/wildchat-qwen3-4b-three-arm-gate-v1/reports/key-a-0001.json

uv run --extra detector python scripts/score_synthid_mean.py \
  --run-dir runs/wildchat-qwen3-4b-three-arm-gate-v1 \
  --watermark-config artifacts/wildchat-wrong-key-private.json \
  --prefix-lengths 50 100 200 400 800 1600 3200 \
  --device cuda \
  --output runs/wildchat-qwen3-4b-three-arm-gate-v1/reports/key-b-0001.json
```

These live reports are diagnostics over a completion-time-biased partial
corpus. Final TPR/FPR claims use the frozen validation thresholds and untouched
test splits.

## Export

The exporter fails on an incomplete source queue by default and validates each
saved response against the frozen job record. A complete gate or full run is
exported into three Hugging Face configurations with six JSONL splits each:

```bash
uv run --extra eval python scripts/export_wildchat_three_arm.py \
  --run-dir runs/wildchat-qwen3-4b-three-arm-gate-v1 \
  --jobs artifacts/wildchat-qwen3-4b-three-arm-v1/pilot-jobs.jsonl \
  --manifest-meta artifacts/wildchat-qwen3-4b-three-arm-v1/manifest.json \
  --output-dir exports/wildchat-qwen3-4b-three-arm-gate-v1 \
  --code-repo-url CODE_REPOSITORY_URL
```

Repeat `--run-dir` when exporting multiple shards. The exporter verifies that
their scientific configurations agree, rejects responses outside a declared
modulo shard, rejects duplicate queue indices, and reports missing rows.

The detector trainer likewise accepts repeated `--run-dir` arguments. It
checks that every shard resolves the private key commitment to the same public
dataset configuration and rejects duplicate job IDs before fitting.

Use `--allow-partial` only for a distinctly named interim snapshot. Exported
rows contain prompts, texts, token IDs, finish/truncation state, model and key
commitments, effective sampler parameters, public watermark parameters,
timestamps, queue identities, and the relative path plus SHA-256 of the raw
local response. The dataset card and export manifest also state the exact
sampler profile. The raw response archive is never overwritten by export.

The complete primary export is locally preserved at
`exports/wildchat-qwen3-4b-three-arm-paper-sampling-v1/` and published as
[`xlr8harder/synthid-qwen3-4b-instruct-2507-wildchat`](https://huggingface.co/datasets/xlr8harder/synthid-qwen3-4b-instruct-2507-wildchat/tree/v1.0).
It contains 120,000 rows with zero missing jobs and repeats the effective
sampler fields on every row. The older
`exports/wildchat-qwen3-4b-three-arm-full-v1/` tree is the Qwen-default
comparison profile, not the primary public dataset.
