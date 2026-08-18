# Container build and validation

The initial release publishes this digest-pinned Dockerfile and validation
commands, not a prebuilt image. The plugin is small while the CUDA/vLLM base is
large and hardware-sensitive; building from the official image keeps the
runtime provenance visible and avoids treating a repackaged GPU stack as an
independently maintained product.

The final release checkout was validated on an RTX 5090 with the contract and
Hugging Face parity suite plus a real-engine Qwen smoke. The machine-readable
environment, checks, and result hashes are in
[`reference/container-validation-vllm-0.18.1.json`](../reference/container-validation-vllm-0.18.1.json).

## Pinned base

- Image: `vllm/vllm-openai:v0.18.1`
- Multi-platform manifest digest:
  `sha256:228113d30448941e7a845f57ef0b3d3ea74ffda81be72ded4f8d6dfab0124fe6`
- Linux/amd64 manifest digest:
  `sha256:049a2c247c64c0e1626a59e8f27113cdb1e1260ed5555ebce57fd566106630cd`
- Linux/arm64 manifest digest:
  `sha256:6aaea8694609df39960a76961807c5956879797c503de9573815a984d0b26407`

The `FROM` line pins the multi-platform digest so Docker selects the matching
platform without following a mutable tag.

## Build

```bash
docker build --pull \
  --file docker/Dockerfile \
  --tag synthid-vllm:0.1.0 \
  .
```

## Contract and parity gate

```bash
docker run --rm --gpus all \
  --entrypoint python3 \
  synthid-vllm:0.1.0 \
  -m pytest -q tests/test_vllm_plugin_contract.py tests/test_hf_parity.py

docker run --rm --gpus all \
  --entrypoint python3 \
  synthid-vllm:0.1.0 \
  scripts/parity_report.py \
    --device cuda \
    --vocab-size 151936 \
    --steps 128 \
    --temperature 0.7 \
    --top-k 100 \
    --top-p 1.0
```

## Real-engine smoke

The offline smoke downloads the pinned Qwen checkpoint unless it is already in
the mounted Hugging Face cache. It runs the ordinary sampler and the custom
SynthID processor through a real vLLM engine.

```bash
docker run --rm --gpus all --ipc=host \
  --entrypoint python3 \
  --volume "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  synthid-vllm:0.1.0 \
  scripts/vllm_smoke.py \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --model-revision cdbee75f17c01a7cc42f958dc650907174af0554 \
    --watermark-config reference/experiment-keys/key-a.json \
    --temperature 0.7 \
    --top-k 100 \
    --top-p 1.0 \
    --max-model-len 4096 \
    --max-num-seqs 2 \
    --max-tokens 64
```

For a network server, keep the official image's `vllm` entrypoint and pass the
plugin explicitly with
`--logits-processors vllm_synthid.processor:VLLMSynthIDLogitsProcessor` and
`--no-async-scheduling`.
