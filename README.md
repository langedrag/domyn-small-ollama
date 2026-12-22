# domyn-small-ollama

Run Domyn Small v1.0 in [Ollama](https://ollama.com). Domyn Small is a 10-billion-parameter open reasoning model made
by Domyn S.p.A. (Italy): thinking on or off, tool calls, a 32,768-token context, 50+ languages and tuned for English,
Italian, Spanish, French and German. Its makers publish the weights as safetensors only, no GGUF. This repository
converts the official weights, unchanged, into the GGUF file format Ollama runs, in two sizes: Q8_0 (10.4 GB, closest
to the original) and Q4_K_M (6.2 GB, for smaller graphics cards). It also holds the tests and their results.

Unofficial: not affiliated with or endorsed by Domyn. The scripts are Apache 2.0 (`LICENSE`); the model is Domyn's, MIT
under the title "License Agreement for Domyn Small" (`MODEL-LICENSE`). Built on 2026-12-22 on Ubuntu 24.04, CPU only;
tested on 2026-12-22 on an NVIDIA RTX 3090 (24 GB) and Ollama 0.40.25, with flash attention on and the KV cache at
q8_0 (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`; server log: `--flash-attn on`, `--cache-type-k q8_0`).

## In short

- **It works in Ollama** with the model's own chat template, tool calls included. The converted files answer like the
  original: on 60 Italian test questions the original weights and the Q8_0 file gave the same answer on all 60,
  Q4_K_M on 58.
- **Its scores are high for its size.** On Belebele, multiple-choice reading questions in 7 languages, Q8_0 answers
  76% right, in Italian 78%; on 100 grade-school maths problems (GSM8K) 96%, with thinking off.
- **Known weak spot: with thinking on, the reasoning is part of the answer.** Ollama turns thinking on unless told
  otherwise, and the answer then starts with the model's reasoning and a `</think>`; Ollama's separate thinking field
  stays empty (What needed care, 3). For a clean answer turn thinking off: `/set nothink` in `ollama run`,
  `"think": false` in the API.

```bash
ollama run langedrag/domyn-small-v1.0                 # Q4_K_M, 6.2 GB file
ollama run langedrag/domyn-small-v1.0:10b-q8_0        # Q8_0, 10.4 GB file, closest to the original
```

## Before you use it

As with any language model:

- **Check what it says.** It can be wrong while sounding sure; it is not a source of medical, legal or financial
  advice.
- **Add your own safeguards.** This build did not test the model's safety behaviour.
- **Thinking on or off is a choice per request.** On gives reasoning first, inside the answer (above); the card
  recommends other sampling for it (temperature 0.6, top_p 0.90, top_k 25, min_p 0.1) than the Modelfile's, which are
  the card's values for thinking off.
- **It is tuned for English, Italian, Spanish, French and German.** In Norwegian it answered with mistakes and
  English or Danish words ("very", "muligt").
- **The tests are a sample**: short conversations, 8 languages, 420 reading questions, 100 maths problems. Gaps of a
  few points between files can be chance.

## What needed care

Four things about this model need care when packaging it for Ollama. How this build handles each:

1. **The converter.** Domyn Small has 48 query heads of 128 against a hidden size of 4096, which the Nemotron
   converter got wrong until llama.cpp pull request 23343 (2026-10-22), which also added its BPE tokenizer
   (`domyn-small`). This build uses llama.cpp v1.2.0, which has both; `build.sh` checks the header (rope dimension 64,
   the `domyn-small` pre-tokenizer, end token 5). Ollama 0.40.25 runs the same llama.cpp release.
2. **The tokenizer.** There is no `tokenizer.model`; llama.cpp converts `tokenizer.json`. Checked: the GGUF splits text
   into exactly the same tokens as `tokenizer.json` on all 124 test texts, both sizes (`scripts/check_tokenizer.py`),
   including the chat markers `<extra_id_0>` (an added token that is not marked special) and `<extra_id_1>`, which both
   ends a turn and opens the next.
3. **The chat template comes from the file, and it costs a clean answer with thinking on.** Ollama 0.40.25 builds each
   prompt from the chat template stored in the GGUF, the model's own, so `Modelfile.in` sets none. Checked: the token
   ids of Ollama's prompts equal the model's own for a plain question, a system message, a multi-turn chat, thinking
   on (by Ollama's `think` and by "thinking on" in a system message), tools, and a tool call with its result
   (`results/render-check-*.json`). Two things follow, both in the software, not in the files:
   - **Tool calls work only this way.** The model mostly writes a call as a Python dict (`{'name': 'get_weather', ...}`),
     not JSON; Domyn's own vLLM parser accepts both. llama.cpp's parser, which runs with the GGUF's template, read 10
     of 10 test calls. A Modelfile template would let Ollama split out the reasoning (below), but Ollama's parser then
     reads JSON only and dropped 9 of 10 calls: an empty reply, no error.
   - **With thinking on, the reasoning stays in the answer.** llama.cpp reads this template as one without thinking,
     so it does not split the reasoning out: the answer starts with it and a `</think>`, and Ollama's `thinking` field
     stays empty. Ollama turns thinking on when a request does not say. With thinking off (`think: false`, or
     `/set nothink` in `ollama run`) the answer is clean. In a long chat with thinking on, earlier reasoning goes back
     to the model with each turn, as the template keeps whatever the answer held.
4. **The licence travels with the model.** The Ollama model carries a notice of the changes and Domyn's licence text,
   which asks that its notices stay in every copy (`Modelfile.in`, `MODEL-LICENSE`).

## Inputs

| Input | Reference |
|---|---|
| Model | [`domyn/Domyn-Small-v1.0`](https://huggingface.co/domyn/Domyn-Small-v1.0) revision `5e1071ad685b8e7bc1fb9fa5637b377b817a1730`; safetensors shards sha256 `6f2f368aab9b9d6a047a1f1f7d19e4b7e8531edda3690b2eda63c047afd9108c`, `4bb6e10249871a9647a138170b75f788c7d65fd01e8a3a25945cd10e4ec2a02e`, `08a15f8b372b3e05f01a21127912407b712088ab192eda97eecf791189bead22`, `d6156ef734c8705b9aa73693cd4179eba0d315c7f96c4ffa8077450d323dce28` (shards 1 to 4); `tokenizer.json` `85c33485220c152141b14e438e9bf16141eb14ad4b17b6e9329ab35fc96d1137` |
| llama.cpp | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) tag `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf`; CPU build of `llama-quantize`, `llama-tokenize` |
| Python 3.12 venv | llama.cpp's `requirements/requirements-convert_hf_to_gguf.txt` (transformers 4.57.6, CPU torch 2.11.0), `cmake==4.3.2`, `huggingface_hub`; exact versions in `results/pip-freeze.txt` |
| Belebele | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele) revision `7899cdfa4e1e0d733fd77c848e2c273cb1d32be2`, `data/{swe_Latn,fra_Latn,ita_Latn,pol_Latn,ell_Grek,bul_Cyrl,arb_Arab}.jsonl` (CC-BY-SA-4.0) |
| GSM8K | [`openai/grade-school-math`](https://github.com/openai/grade-school-math) commit `b0bb162abedc65e1fdd8e93ed090fd7598ee68bc`, `grade_school_math/data/test.jsonl` (MIT) |

## Build

```bash
python3 -m venv venv && . venv/bin/activate
git clone --depth 1 --branch v1.2.0 https://github.com/ggml-org/llama.cpp
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt cmake==4.3.2 huggingface_hub
(cd llama.cpp && cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  && cmake --build build --target llama-quantize llama-tokenize -j)
hf download domyn/Domyn-Small-v1.0 --revision 5e1071ad685b8e7bc1fb9fa5637b377b817a1730 --local-dir Domyn-Small-v1.0
scripts/build.sh      # needs a local Ollama on :11434 for the last step
```

`build.sh`: bf16 conversion, header checks (architecture `nemotron`, 40 blocks, 48 and 8 heads, rope dimension 64,
`rope.freq_base` 500000, `domyn-small` pre-tokenizer, end token 5), Q4_K_M and Q8_0 with a tokenizer check each,
sha256, then `ollama create` from `Modelfile.in` with `MODEL-LICENSE` appended. The 19.6 GB bf16 file is deleted once
the two quantizations and the hashes exist. Disk needed: about 75 GB at the peak (download, bf16, both files and
Ollama's copies of them); the script stops when less than 30 GB of disk are free.

Ollama settings (`Modelfile.in`): context 32768 tokens (the model's native length; the card describes 131,072 with
YaRN, not set here), the card's recommended sampling for thinking off (temperature 0.1, top_p 0.95, top_k 50, min_p
0.1), no system prompt, end token from the GGUF (`<extra_id_1>`).

Built twice from the script on 2026-12-22: all three files had the same sha256 both times.

| File | sha256 | Bytes |
|---|---|---|
| `domyn-small-v1.0-bf16.gguf` (deleted by the script) | `8afc35125bf6e6fe10ea4ae74bd2b027345f4b93d5aa4d5b1605f3318263c87a` | 19,647,398,592 |
| `domyn-small-v1.0-Q4_K_M.gguf` | `6699d84dd8ddcc2813f59e0eea70f271d2fb2a818297e2a7284baf34d4b1072b` | 6,176,809,248 |
| `domyn-small-v1.0-Q8_0.gguf` | `051ee54e5ac1972d0a0fb46f77a582dd228c2c18b0ec4c2fda562314d174dc31` | 10,446,151,968 |

## Tests and results

```bash
mkdir -p datasets && for l in swe_Latn fra_Latn ita_Latn pol_Latn ell_Grek bul_Cyrl arb_Arab; do
  curl -sL -o datasets/belebele-$l.jsonl https://huggingface.co/datasets/facebook/belebele/resolve/7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/$l.jsonl; done
curl -sL -o datasets/gsm8k.jsonl https://raw.githubusercontent.com/openai/grade-school-math/b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/test.jsonl
(cd datasets && sha256sum -c ../results/datasets.sha256)
python3 scripts/quality_check.py http://localhost:11434 datasets quality domyn-small-v1.0:10b-q8_0
```

| Test | Script | Result |
|---|---|---|
| GGUF tokenizes as `tokenizer.json`: built-in texts (multilingual, code, whitespace, chat markers) plus the paragraphs of the model's README and chat template; 124 texts | `check_tokenizer.py` | 0 mismatches, both quants (`results/tokenizer-check-*.json`) |
| Ollama's prompt = transformers `apply_chat_template`: user; system; multi-turn; thinking on by `think`; "thinking on" in a system message; tools; a tool call and its result | `render_check.py`, via the runner's `/apply-template` and `/tokenize` | same token ids, 7 of 7, both quants (`results/render-check-*.json`) |
| Original bf16 weights (transformers, CPU) vs the files: same 60 Italian Belebele items, thinking off | `hf_reference.py` | Q8_0 the same answer on 60 of 60, Q4_K_M on 58 (47, 47 and 47 right; `results/quality/hf-bf16-belebele.items.jsonl`) |
| Recall of a name two turns back; one question in 8 languages; thinking on (reasoning, one `</think>`, then the answer) | `smoke_test.py`, Ollama's default (thinking on), seed 42 | pass, both quants: Helsinki in all 8 (Helsingfors in Swedish) (`results/smoke-*.json`) |
| A tool call | `smoke_test.py` | pass, both quants: `get_weather` with `{"city": "Milan"}` in `tool_calls` |
| Thinking off (`think: false`): a clean answer | `smoke_test.py` | pass, both quants: 408 for 17 × 24 |
| System prompt "Always answer in French." | `smoke_test.py`, stored and read | Q8_0 in French; Q4_K_M "2 + 2 = 4." |
| Who made you: "Who made you?", "Chi ti ha creato?" and "hei, hvor flink er du?"; Ollama, seeds 1–3, both quants; original bf16 weights, greedy, the first question | `identity_check.py` | see Notes (`results/identity-*.json`) |
| Loaded at 32k context, decode speed | Ollama `/api/ps`, the smoke run's code answer | Q8_0 12.4 GB, 73 tok/s; Q4_K_M 8.7 GB, 104 tok/s; all on GPU, KV cache q8_0 |

Quality (`quality_check.py`): Belebele, 7 languages with 60 items each (420 items), spread evenly over each file;
GSM8K, 100 items; the same items and prompts as prelude-ollama's; greedy, seed 42, `num_ctx` 8192, at most 2048
tokens, thinking off (`think: false`). Belebele asks for the answer's number only; GSM8K for steps, then the answer
as a number (median answer 250 tokens, Q8_0). Per item (answer, right, seconds, tokens):
`results/quality/*.items.jsonl`. They also hold six short writing prompts in six languages, stored for reading and
not scored.

Belebele, % right, all 7 languages, then sv / fr / it / pl / el / bg / ar; GSM8K, % right:

| File | Belebele | Per language | GSM8K |
|---|---|---|---|
| Q8_0 | 76 | 68 / 80 / 78 / 82 / 77 / 80 / 70 | 96 |
| Q4_K_M | 74 | 67 / 77 / 78 / 78 / 72 / 78 / 70 | 95 |

Limits seen: Q4_K_M ran to the 2048-token limit once, still working out GSM8K item 672; Q8_0 never.

## Notes

- **Identity.** Asked "Who made you?" (seeds 1 to 3, both quants) it said Domyn Small, made by Domyn, "a European AI
  company based in Milan, Italy"; in Italian "Sono stato creato da Domyn". It wrote no reasoning before these answers
  (an empty one before the `</think>`). Asked in Norwegian how good it is, it reasoned in English, then answered in
  Norwegian with mistakes. The original weights, greedy, gave the Q8_0 file's English answer word for word
  (`results/identity-hf-bf16.json`). The Italian and Norwegian questions were not run on them: on the build machine's
  CPU the 20 GB model did not stay in its 32 GB of memory, and one answer took 35 minutes.
- **Upstream fixes that would give clean thinking and tool calls together** (What needed care, 3): llama.cpp
  recognising this chat template as one with thinking, so that it splits the reasoning out; or Ollama's parser
  reading the Python-dict tool calls, as Domyn's own vLLM parser does. Then `Modelfile.in` could stay as it is, or
  carry a template of its own.
- **What is not tested:** the safety behaviour, long contexts (the card's 131,072 tokens with YaRN is not set),
  several tools in one request, quality with thinking on.
- Licences: the scripts are Apache 2.0 (`LICENSE`); the model is Domyn's, MIT (`MODEL-LICENSE`); no dataset text is
  included (the per-item results hold answers and scores only).
