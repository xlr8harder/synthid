# AIME 2026 results

Two paired Qwen3-4B-Thinking-2507 AIME campaigns were completed. They use the
same model revision and native BF16 precision but different sampling profiles,
so they should be reported separately rather than pooled.

| Sampling profile | Repeats per problem | Unwatermarked | SynthID Key A | Difference | Exact paired p |
|---|---:|---:|---:|---:|---:|
| temperature 0.7, top-k 100, top-p 1.0 | 16 | 81.25% (390/480) | 81.67% (392/480) | +0.42 pp | 0.888 |
| temperature 0.6, top-k 20, top-p 0.95 | 64 | 81.77% (1570/1920) | 81.93% (1573/1920) | +0.16 pp | 0.874 |

The exact paired p-values are two-sided exact McNemar tests over response pairs.
Neither campaign provides evidence of a quality difference. The reference
SynthID sampling profile is the first row and is the result used in the article
figure.

## Final parser replay

Every saved response was replayed through the MathArena parser from commit
`a11194deff8c67a232974a383795e8a2776b4c6f` using that commit's
`configs/competitions/aime/aime_2026.yaml` configuration. The checkout was
required to be clean, and the scorer records hashes of the parser, manual
mapping file, competition configuration, problem manifest, run manifest, and
response tree.

The replay produced no MathArena parser warnings and no parse failures across
all 4,800 responses. Compared with the provisional parser:

- The reference-sampler avg@16 result changed one correctness decision. A
  nested arithmetic expression inside `\boxed{}` was correctly reduced by
  MathArena to 754.
- The original-sampler avg@64 result changed three correctness decisions: two
  base responses and one SynthID response. Each contained a correct arithmetic
  expression inside the final box.

The reproducible scorer is `scripts/replay_aime_matharena.py`. Final reports:

- `runs/aime2026-qwen3-4b-thinking-key-a-paper-sampling-k16-v1/reports/matharena-final-score.json`
- `runs/aime2026-qwen3-4b-thinking-key-a-k64-sync-v1/reports/matharena-final-score.json`

The earlier `final-score.json` files are retained as immutable provisional
snapshots rather than overwritten.
