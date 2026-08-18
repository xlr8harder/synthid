# Release status

This records the publication boundary for the initial SynthID release. The
code license is MIT and the experiment-only watermark keys are intentionally
disclosed for reproduction.

## Published repositories

- Canonical project home: <https://github.com/xlr8harder/synthid>
- Dataset: <https://huggingface.co/datasets/xlr8harder/synthid-qwen3-4b-instruct-2507-wildchat>,
  release tag `v1.0`, initial content commit
  `5dc8f92ae083944e3b4670a82dad4d8eeb2c035b`
- Detectors: <https://huggingface.co/xlr8harder/synthid-qwen3-4b-instruct-2507-detectors>,
  release tag `v1.0`, initial content commit
  `b93ba2311dacf241097f819f12c7feff300dc776`

Both Hugging Face cards link back to the canonical GitHub repository. GitHub
links to the two immutable `v1.0` Hub tags.

## Review-ready artifacts

### Code

The repository root is the intended `xlr8harder/synthid` source tree. A
deterministic review copy can be built with `scripts/stage_code_release.py`.
It allowlists the package, tests, public scripts, documentation, frozen
sampling table, and two approved key disclosure files; excludes local runs,
generated corpora, and the deferred blind removal scripts; and rejects either
complete experiment key sequence anywhere outside its one approved file.

The package builds as both a pure-Python wheel and source distribution. The
current CPU test gate passes 74 tests; two vLLM integration checks are skipped
on this host because vLLM is not installed here.

The digest-pinned release container passed its final RTX 5090 gate with Python
3.12.13, PyTorch 2.10.0+cu129, Transformers 4.57.6, and vLLM 0.18.1. Its seven
vLLM contract and Hugging Face parity tests passed. A 151,936-vocabulary,
128-step conformance run at the exact primary sampler produced bit-exact
sampling-table values, g-values, and dense logits; `sparse_support` had maximum
probability error `3.5762786865234375e-7`, below the declared `1e-6` bound.
The same image also loaded the pinned Qwen revision in native BF16 through a
real vLLM engine and generated both ordinary-vLLM and key-A outputs. The
complete machine-readable record is
`reference/container-validation-vllm-0.18.1.json`.

### Dataset

The primary Hub input is
`exports/wildchat-qwen3-4b-three-arm-paper-sampling-v1/`:

- 120,000/120,000 rows and zero missing jobs;
- 20,000 matched prompt IDs aligned across all three arms;
- 60,000 mutually disjoint unmatched prompt IDs;
- temperature 0.7, top-k 100, top-p 1.0, min-p 0;
- Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554` in native BF16;
- 4,096 maximum generated tokens; and
- dataset-export SHA-256
  `0c3fae605dca803d8d617b7901d3fd8fc655a8dd171406ef2719de105a2a7dca`.

The complete top-k-20/top-p-0.8 corpus is retained as a sampler ablation at
`exports/wildchat-qwen3-4b-three-arm-full-v1/`; it is not the primary Hub
input and must not be uploaded under the same three configuration names.

### Detectors

The primary Hub model input is
`exports/synthid-qwen3-4b-instruct-2507-detectors-release-v2/`. It
contains six independently loadable Bayesian detector bundles, their training
reports, the fixed 200-token/1%-validation-FPR transfer grid, and a checksummed
release manifest. Staging validates the source dataset sampler, frozen table
hash, and key commitments before copying the models.

At the primary same-model operating point, key A reaches 71.09% TDR on its
matched test and 70.73% on its unmatched test; key B reaches 67.51% and
66.93%. Those are individual-sample decisions at thresholds selected only on
the corresponding unwatermarked-Qwen validation negative. The complete model
card retains all same-key, wrong-key, unwatermarked, human-ELI5, and original-
WildChat rows with their eligible counts.

## Publication status

The initial code, dataset, and detector family are public. The local release
audit verified 117 code files, all 120,000 dataset rows, and all six detector
variants before publication; it found no private fields in the dataset or
detector releases, and their two key commitments match the disclosed research
keys in GitHub.

The code and detector weights use MIT. The generated corpus remains ODC-BY-1.0
because its prompts derive from the ODC-BY WildChat source. The release ships a
digest-pinned Dockerfile and validation commands rather than a hosted image.

The AIME and IFBench experiments are separately preserved evaluation evidence;
their completion is not required to upload the initial code, WildChat corpus,
and detector family.
