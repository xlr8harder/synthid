# syntax=docker/dockerfile:1
ARG VLLM_BASE="vllm/vllm-openai:v0.18.1@sha256:228113d30448941e7a845f57ef0b3d3ea74ffda81be72ded4f8d6dfab0124fe6"
FROM ${VLLM_BASE}

LABEL org.opencontainers.image.title="vLLM SynthID reproduction environment" \
      org.opencontainers.image.source="https://github.com/xlr8harder/synthid" \
      org.opencontainers.image.licenses="MIT"

WORKDIR /workspace/synthid
COPY LICENSE README.md pyproject.toml ./
COPY reference ./reference
COPY scripts ./scripts
COPY src ./src
COPY tests ./tests

RUN python3 -m pip install --no-cache-dir -e ".[test]"
