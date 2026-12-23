# domyn-small-ollama: agent guide

Packages **Domyn Small v1.0** (`domyn/Domyn-Small-v1.0`, nemotron, MIT under "License Agreement for Domyn Small",
not gated) for Ollama: the maker publishes no GGUF. The job is the same as
[prelude-ollama](https://github.com/langedrag/prelude-ollama) and pllum-ollama: read their READMEs and scripts first;
pllum-ollama is the closest worked example. 10 B parameters, made by Domyn S.p.A. (Italy), a dual-mode (thinking
on/off) reasoning model with tool calls, optimised for English, Italian, Spanish, French and German.

## Status

Built and tested 2026-12-22 (README); on GitHub since 2026-12-23; not on ollama.com until the maintainer's go.

## What needs care

- **Thinking is switched in the prompt text**: "thinking on" in a system message, or the template's
  `enable_thinking` (Ollama's `think`); otherwise the template closes an empty `<think></think>`. `<think>` is plain
  text, not a token.
- **The end token is the turn marker**: `<extra_id_1>` (id 5) ends a turn and opens the next one.
- **`<extra_id_0>` (the System marker) is an added token but not special**: the tokenizer check has it in a sample.
- **No `tokenizer.model`**: llama.cpp converts the BPE `tokenizer.json` with the pre-tokenizer `domyn-small`
  (llama.cpp pull request 23343, in v1.2.0); the runtime must know that name too.
- **48 heads × 128 ≠ 4096 hidden**: the converter uses `head_dim` for the rope dimension (64, partial rotary 0.5);
  the header check holds it.
- **Tool calls** use `<tool_call>` in the reply, mostly as a Python dict (`{'name': ...}`), not JSON. Ollama's
  Go-template parser drops those; llama.cpp's parses them. So no `TEMPLATE` in the Modelfile: the GGUF's template
  runs, and llama.cpp reads it as not thinking, so with `think` on the reasoning stays in `content` before a `</think>`.

## Rules

- Weights unchanged: conversion and quantization only; no retraining, no merged adapters.
- Pin every input: the model's revision and the sha256 of its weights, llama.cpp tag and commit, Python packages
  (`results/pip-freeze.txt`), the date. README *Inputs* table, as prelude-ollama.
- The README's `## Build` fenced bash block must work verbatim from a fresh clone with nothing outside the
  repository: anyone must be able to rebuild the files byte for byte.
- The build is deterministic: build twice, compare sha256 (`results/sha256.txt`).
- Test on a stated Ollama version and settings (flash attention, KV cache type), and state them in the README.
- Run what the model wrote nowhere: parse and store only.
- CPU is enough for conversion and quantization; run long jobs where their progress can be watched.
- Secrets never in the repository.
- Nothing is pushed, published or uploaded without the maintainer's go.
- Commit messages carry the why; files say what is true now.

## Work plan

1. Read the model's repository: `config.json`, tokenizer files, chat template, card, licence text, generation
   config. Done: what needs care, above.
2. llama.cpp supports the architecture at a current tag: v1.2.0. Done.
3. Trial conversion; confirm the header checks in `scripts/build.sh`.
4. Build Q4_K_M and Q8_0; header checks; tokenizer check against the original; sha256. Build twice.
5. Tests: render check (Ollama's prompt equals the model's own template), smoke (with thinking and a tool call),
   identity, a quality comparison against the original weights.
6. README: what it is, in short, before you use it, what needed care, inputs, build, tests, notes.
