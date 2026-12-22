<!-- The text of ollama.com/langedrag/domyn-small-v1.0: the description field, then the readme, pasted as is. -->

## Short description (one line)

Unofficial package of Domyn Small v1.0: a 10B open reasoning model from Domyn (Italy), with thinking on or off and tool calls.

## Readme

**Unofficial.** This is an Ollama package of Domyn's [Domyn Small v1.0](https://huggingface.co/domyn/Domyn-Small-v1.0). It is not made or endorsed by Domyn. If they publish an official Ollama version, this page will point to it.

Domyn Small is a 10-billion-parameter open reasoning model made by Domyn S.p.A. in Milan. It can think before it answers or answer directly, and it can call tools. It is tuned for English, Italian, Spanish, French and German.

```
ollama run langedrag/domyn-small-v1.0                 # Q4_K_M, 6.2 GB file
ollama run langedrag/domyn-small-v1.0:10b-q8_0        # Q8_0, 10.4 GB file, closest to the original
```

### What this package is

- **Source:** the official weights, `domyn/Domyn-Small-v1.0` revision `5e1071ad`. Licence: MIT ("License Agreement for Domyn Small"), with the full text included.
- **Changed:** the weights were converted to GGUF and quantized to Q4_K_M and Q8_0. The result was checked to split text exactly like the original tokenizer.
- **Not changed:** there was no extra training. The chat template is the model's own.
- **Settings:** context 32,768 tokens, the model's native length. Sampling: the model card's values for thinking off (temperature 0.1, top_p 0.95, top_k 50, min_p 0.1). No system prompt.

### Thinking shows up in the answer

Ollama turns thinking on unless you say otherwise. With this model the reasoning then comes first, inside the answer, followed by `</think>`, instead of in Ollama's separate thinking field. For a clean answer, turn thinking off: type `/set nothink` in `ollama run`, or send `"think": false` to the API.

Why: the software that reads the model's reply does not recognise this model's thinking format. Ollama's other route would separate the thinking, but it loses most of the model's tool calls, so this package does not use it.

### Tests

Tested on 2026-12-22 with Ollama 0.40.25 on an RTX 3090 (24 GB).

- On 60 Italian test questions, the original weights and the Q8_0 file gave the same answer on all 60, the Q4_K_M file on 58.
- On Belebele (reading questions in 7 languages, 420 items), Q8_0 got 76% right and Q4_K_M 74%. On 100 grade-school maths problems (GSM8K): 96% and 95%, with thinking off.
- Tool calls worked in every test, with thinking on and off.
- Memory at 32K context, measured with the KV cache at q8_0: 12.4 GB (Q8_0) and 8.7 GB (Q4_K_M). With the KV cache at its default (f16) it needs more.

The method, scripts and every result are at [github.com/langedrag/domyn-small-ollama](https://github.com/langedrag/domyn-small-ollama).

### Before you use it

As with any language model:

- **Check what it says.** It can be wrong while sounding sure. It is not a source of medical, legal or financial advice.
- **Add your own safeguards.** Its safety behaviour was not tested here.
- **It is strongest in its five languages.** In Norwegian it answered with mistakes and stray English or Danish words.

Questions or problems: [GitHub issues](https://github.com/langedrag/domyn-small-ollama/issues).
