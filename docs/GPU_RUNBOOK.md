# GPU runbook

## Non-negotiable shape

Every `(problem_id, sample_index, arm)` is an independent `n=1` work item.
The client maintains a large parallel queue; vLLM continuously batches only
the active prefill/decode steps. We do not use the provider Batch API and do
not submit one request with a giant `n`, because either would make incremental
scoring, retries, and memory ownership worse.

The queue is ordered in balanced rounds. For each sample index it visits all
30 problems and alternates base/SynthID ordering within each problem. Live
reports expose three different estimates:

- all completed responses (fast, but biased toward short/easy completions);
- completed base/SynthID pairs with the same problem and sample index;
- the balanced frontier, the largest `k` for which every problem and both arms
  have all sample indices below `k`.

Only the latter two should guide an in-progress comparison.

The rented host runs only vLLM and the custom logits processor. An SSH local
forward exposes its loopback port as `127.0.0.1:8000` on this workstation; the
queue client, reports, raw Prometheus snapshots, and all response/attempt files
run and persist here. Stream server stdout/stderr over SSH into the local run
tree as well. Losing or restarting a pod can therefore lose an in-flight
request, but not a completed response or monitoring snapshot.

## Why KV cache is the capacity limit

`Qwen/Qwen3-4B-Thinking-2507` has 36 layers, 8 KV heads, and head dimension
128. KV storage per token is therefore:

```text
2 (K,V) * 36 * 8 * 128 * bytes_per_element
= 144 KiB/token in BF16
```

The observed MathArena Qwen sample has mean output length 21,206 tokens and
p95 40,022. Ignoring the short prompt, that is about 2.91 GiB BF16 per
mean-length active request and 5.50 GiB BF16 at p95.
The global queue may be arbitrarily large, but `--max-num-seqs` must be tuned
against these active-sequence costs.

A short benchmark is not a capacity test. Early in a run, many sequences are
short and KV usage makes an unsafe concurrency look healthy. A tuning point is
interpretable only after a real-output soak reaches mature KV pressure. Select
primarily by sustained output tokens/second with a persistently deep client
queue. A small stable preemption rate is acceptable when scheduler admission
control still improves throughput; reject regimes where recomputation grows
and sustained throughput falls.
The relevant server metrics are:

- `vllm:kv_cache_usage_perc`
- `vllm:num_preemptions` (exported counter may have `_total`)
- `vllm:num_requests_running`
- `vllm:num_requests_waiting`
- `vllm:generation_tokens` (exported counter may have `_total`)

Preemption is vLLM's term for evicting a sequence's KV state and later
recomputing it. A full waiting queue is expected. Record preemptions per million
generated tokens and judge them with throughput rather than imposing a
zero-preemption rule.

## Prime Intellect starting point

The installed tool is Prime CLI `0.6.20` (`uv tool run prime --plain ...`). On
2026-08-17 its read-only availability query showed:

- one H200 141 GB SXM5 spot instance in Finland at $2.00/GPU-hour;
- H200 141 GB SXM5 on-demand instances at $4.00-$4.50/GPU-hour;
- no single B200 in stock at that instant;
- one RTX PRO 6000 Blackwell 96 GB at $1.80/GPU-hour.

Availability and price are volatile. Start with one H200. Spot is suitable for
the resumable tuning/pilot queue; use on-demand or multiple independently
resumable spot replicas only after measuring tokens/second/dollar.

Do not provision until the exact image, disk, and vLLM version are recorded.
The software target is vLLM `0.18.1`; it contains the custom processor contract
used by this package. The stable vLLM dependency requires Transformers `<5`,
and local parity currently pins Transformers `4.57.6`. Patch release `0.18.1`
is necessary because `0.18.0` fails at startup on Python 3.10 in
`standalone_compile.FakeTensorMode`; preserve that failed smoke log as part of
the environment decision.

The main experiment always uses the model's native precision. Its published
config declares BF16 weights, so launch with `--dtype bfloat16` and
`--kv-cache-dtype auto`; for this model that also means BF16 KV cache. FP8 or
quantized weights/KV would be a separately named future ablation, not a tuning
choice for the main comparison.

Launch with `--no-async-scheduling`. vLLM 0.18 async scheduling exposes a
trailing `-1` placeholder, rather than the latest generated token, to the
custom logits-processor state. That makes an autoregressive n-gram watermark
incorrect even though the server otherwise runs successfully. The plugin now
fails at startup when it detects async scheduling.

For the non-thinking WildChat three-arm corpus, pin the model revision and
start with a deep scheduler plus an even deeper client queue:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --no-async-scheduling \
  --max-num-seqs 512 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.95 \
  --logits-processors vllm_synthid.processor:VLLMSynthIDLogitsProcessor
```

Use `--max-in-flight 1024` on the local queue client initially. Tune the server
by mature KV-pressure throughput and preemptions, not by early active-sequence
counts. The exact local client, resume, scoring, and export commands are in
[WILDCHAT_THREE_ARM_DATASET.md](WILDCHAT_THREE_ARM_DATASET.md).

## Gate 1: canonical prompts and local conformance

```bash
uv run --extra eval python scripts/prepare_aime2026.py \
  --output artifacts/aime2026-prompts.json

uv run --extra test --extra eval pytest -q

uv run --extra test python scripts/parity_report.py \
  --device cpu --vocab-size 151936 --steps 8 \
  --output artifacts/parity-cpu.json
```

The current CPU result is dense-HF bit exact and has maximum sparse/HF
probability delta `2.98e-7`, within the declared `1e-6` candidate-reduction
bound. The manifest builder uses the canonical 30-row
`MathArena/aime_2026` dataset. It intentionally rejects the accumulated output
dataset as a prompt source because that file contains historical revisions of
problems 10, 11, and 13.

## Gate 2: GPU conformance and functional smoke

Inside the exact vLLM environment:

```bash
pip install -e .
pytest -q tests/test_vllm_plugin_contract.py

python scripts/parity_report.py \
  --device cuda --vocab-size 151936 --steps 8 \
  --output artifacts/parity-gpu.json

python scripts/benchmark_processor.py \
  --device cuda --batch-size 32 --vocab-size 151936 \
  --warmup 10 --iterations 100 --include-dense

python scripts/vllm_smoke.py --max-tokens 128
```

Do not run AIME until the contract test, CUDA parity report, and real-engine
base/SynthID smoke all pass. HF and vLLM use different random sampling
implementations, so exact next-token identity is not the conformance target;
post-processor probability distributions are.

## Gate 3: sampler overhead and steady-state concurrency

Use one model replica per GPU (`tensor_parallel_size=1`). For this dense 4B
model, independent replicas avoid tensor-parallel communication and maximize
aggregate throughput. Keep BF16 weights and BF16 KV fixed throughout tuning.

For an H200, start these `--max-num-seqs` sweeps:

- 16, 24, 32

Keep a client queue of at least 4x the active concurrency. Prompts are short,
so `--max-num-batched-tokens` is secondary; begin at 8192 and test 4096/16384
only after the concurrency knee is understood.

During every soak:

```bash
python scripts/monitor_vllm.py \
  --base-url http://127.0.0.1:8000 \
  --output-dir runs/TUNING/metrics/MAXSEQS-CONDITION \
  --interval 5

python scripts/analyze_vllm_metrics.py \
  runs/TUNING/metrics/MAXSEQS-CONDITION \
  --label MAXSEQS-CONDITION
```

Select by sustained generation tokens/second and tokens/second/dollar after
cache pressure is reached. The scientific baseline
uses the plugin's `base_filter` mode so both arms have identical HF
temperature/top-k/top-p behavior; ordinary vLLM sampling is only a diagnostic
throughput reference. Also compare base-only and mixed base/SynthID runs; if
SynthID reduces end-to-end output throughput by
more than roughly 5-10%, include the measured overhead in the scale budget.
The exact-support plugin is frozen for this study: further Triton/native
optimization is justified only if its cost can be amortized across several
large experiments. Correctness and matched-arm filtering take priority over a
small one-run compute saving.

## Gate 4: baseline plausibility pilot

Start with baseline `K=4` (120 outputs), using the work queue and real 81,920
token cap:

```bash
python scripts/run_aime2026.py \
  --problems artifacts/aime2026-prompts.json \
  --run-dir runs/aime2026-qwen4b-pilot \
  --target-k 1024 --enqueue-k 4 --arms base \
  --max-in-flight 256

python scripts/summarize_run.py \
  --problems artifacts/aime2026-prompts.json \
  --run-dir runs/aime2026-qwen4b-pilot \
  --output runs/aime2026-qwen4b-pilot/baseline-k4.json

python scripts/check_baseline_pilot.py \
  runs/aime2026-qwen4b-pilot/baseline-k4.json
```

The public Qwen run provides a reference accuracy of 82.5% and mean output
length 21,206 over 120 outputs. The automated gate deliberately uses broad
investigation bounds (72-92% accuracy and 10k-35k mean tokens), plus parser and
truncation checks. Failure means stop and inspect prompts, chat template,
generation config, precision, finish reasons, and per-problem behavior. It
does not mean tune sampling to force agreement.

After baseline plausibility, fill the SynthID `K=4` cells in the same run, then
advance both arms to `K=16`. Do not jump directly to 1024.

## Ongoing reports

Run this beside inference:

```bash
python scripts/summarize_run.py \
  --problems artifacts/aime2026-prompts.json \
  --run-dir runs/aime2026-qwen4b-main \
  --watch 60 \
  --reports-dir runs/aime2026-qwen4b-main/reports
```

It writes immutable score snapshots and prints all-completed, paired, and
balanced-frontier summaries. The live integer parser is deliberately labeled
provisional. Before publication, replay every response through the exact
MathArena parser at commit `a11194deff8c67a232974a383795e8a2776b4c6f` and
audit every warning or parse failure.

## Preservation and sharing

Each successful response file contains the exact request, full response,
prompt and completion token IDs, timing, finish reason, and usage. Failed
attempts retain their request and any HTTP status, headers, and raw body. A new
run also snapshots the canonical prompt manifest and complete harness code
under `provenance/`. A restart simply queues stable job IDs whose response
files are missing; tuning controls such as `--max-in-flight` and `--enqueue-k`
may change between invocations.

After the server starts, capture its environment over SSH directly into a
local file, without dumping secrets. For example:

```bash
ssh REMOTE 'cd /workspace/synthid && .venv/bin/python scripts/capture_environment.py --stdout --server-command "vllm serve Qwen/Qwen3-4B-Thinking-2507 --dtype bfloat16 --kv-cache-dtype auto --no-async-scheduling ..."' \
  > runs/aime2026-qwen4b-pilot/provenance/remote-environment.json
```

Tee server stdout/stderr into `RUN/server/`, and retain every raw Prometheus
snapshot and live score snapshot. Once all writers have stopped, create and
verify the content manifest before making a compressed archive:

```bash
python scripts/checksum_run.py runs/aime2026-qwen4b-main
python scripts/checksum_run.py --verify runs/aime2026-qwen4b-main
tar --zstd -cf aime2026-qwen4b-main.tar.zst -C runs aime2026-qwen4b-main
sha256sum aime2026-qwen4b-main.tar.zst
```

Exact token IDs preserve the observable generations and let us recompute
SynthID g-values. Saving every vocabulary-sized logit vector would be
prohibitively large and would perturb throughput, so logits are not part of
the standard artifact.

## Scale-up arithmetic

At the observed mean length, `30 * 1024 * 2` responses require roughly 1.303
billion output tokens. Horizontal replicas reduce wall time but not total
GPU-hours. Scale only after the exact mixed-arm soak yields measured sustained
tokens/second/GPU and the `K=4` then `K=16` gates are clean. Each replica can
consume a disjoint deterministic subset of work items and write to its own run
shard; merge only by the stable `(problem_id, sample_index, arm)` identity and
fail on duplicates.
