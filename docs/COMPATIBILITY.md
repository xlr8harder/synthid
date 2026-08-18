# Compatibility contract

This project does not promise identical generated text between Hugging Face
Transformers and vLLM. The engines use different model kernels and sampling
implementations, so the same prompt and request seed can diverge even when they
sample from effectively the same distribution.

Compatibility is tested at three narrower layers:

1. **Integer watermark core:** given the same sampling table, SynthID keys,
   generated-token context, and candidate token IDs, the table lookup and
   g-values must be bit-exact with Transformers.
2. **Dense conformance reference:** given the same input-logit tensor on the
   same device and software stack, temperature, top-k, top-p, and dense
   SynthID processing must return a tensor bit-exact with Transformers.
3. **Optimized vLLM path:** `sparse_support` must preserve the same finite
   support and differ from the dense-reference probability distribution by at
   most `1e-6` per token. It is not required to return byte-identical logits,
   because it omits full-vocabulary zero-probability entries from floating
   point reductions.

The H200 Qwen conformance gate used the full 151,936-token vocabulary and the
study parameters (`temperature=0.7`, `top_k=20`, `top_p=0.8`). The dense path
was bit-exact; `sparse_support` had maximum probability error
`4.76837158203125e-7` and maximum total-variation distance
`4.2302974634367274e-7`. An A100 gate passed the same bound. A separate BF16
audit found a top-k boundary tie in 30,768 of 122,880 real Qwen Thinking token
positions, so the released experiment uses `sparse_support`, which preserves
HF's threshold-based tie expansion, rather than the deliberately inexact
`sparse_fast` mode.

## Sampling-table portability

Transformers constructs the table with `torch.Generator(device=device)`.
PyTorch's CPU and CUDA generators do not produce the same table for the same
integer seed. For the study's standard size and seed, the raw int64 table
hashes observed locally are:

- CUDA: `cb6af87dfb8414177e71cbc9c2790a771a8018ce1925916b160ab1b8f327dbad`
- CPU: `03f5cf50b0ca8eac3d92997927f953debae1a0a48b6eab992f282046da8db6d1`

Consequently, `sampling_table_seed=0` alone is not a portable byte-level table
identifier across device types. Generation and the successful detector gate
both used CUDA. The reproduction package therefore includes the exact table
exported from Hugging Face at
`reference/sampling-table-seed0-cuda.int64le`, records its SHA-256, and loads
that table for detector feature extraction rather than silently regenerating
it on CPU.

## End-to-end evidence

The valid synchronous H200 gate generated 2,000 saved WildChat responses with
the optimized processor. A Bayesian detector trained independently on an RTX
5090 achieved full-sequence AUROC 0.927 on matched-prompt test rows and 0.909
on different-prompt rows. Scoring the same text with an independent wrong key
gave AUROC 0.502 at 512 tokens. This tests vLLM batch-state integration and key
specificity in addition to the tensor-level conformance tests.

vLLM must be launched with `--no-async-scheduling`. vLLM 0.18.1's async
scheduler does not expose the newly sampled token to this custom-processor API
soon enough to build the next SynthID context. The plugin rejects that mode at
startup.
