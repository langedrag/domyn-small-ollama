#!/bin/bash
# Builds the Domyn Small v1.0 GGUFs and Ollama models. CPU only.
# Run in the work folder (Domyn-Small-v1.0/, llama.cpp/ with llama-quantize and llama-tokenize built, venv/):
#   scripts/build.sh > build.log 2>&1
# Each step logs one line; a failed check stops the script (set -e).
set -euo pipefail
. venv/bin/activate
L=llama.cpp
OUT=domyn-small-v1.0
TAG=domyn-small-v1.0:10b
HF=Domyn-Small-v1.0   # the download folder; the converter names the model after it (general.name)
log() { echo "$(date -Is) $*"; }
disk() { g=$(df --output=avail -BG . | tail -1 | tr -dc 0-9); [ "$g" -ge 30 ] || { log "STOP only ${g} GB free"; exit 1; }; log "${g} GB free"; }
mkdir -p results

log "1 convert bf16"; disk
python $L/convert_hf_to_gguf.py $HF --outtype bf16 --outfile $OUT-bf16.gguf > results/convert.log 2>&1
python $L/gguf-py/gguf/scripts/gguf_dump.py --no-tensors $OUT-bf16.gguf > results/gguf-header.txt
grep -q "general.architecture = 'nemotron'" results/gguf-header.txt
grep -q "nemotron.block_count = 40" results/gguf-header.txt
grep -q "nemotron.attention.head_count = 48" results/gguf-header.txt
grep -q "nemotron.attention.head_count_kv = 8" results/gguf-header.txt
grep -q "nemotron.rope.dimension_count = 64" results/gguf-header.txt      # partial_rotary_factor 0.5 of head_dim 128
grep -q "nemotron.rope.freq_base = 500000.0" results/gguf-header.txt
grep -q "tokenizer.ggml.pre = 'domyn-small'" results/gguf-header.txt
grep -q "tokenizer.ggml.eos_token_id = 5" results/gguf-header.txt           # <extra_id_1>
log "header ok"

for q in Q4_K_M Q8_0; do
  log "2 quantize $q"; disk
  $L/build/bin/llama-quantize $OUT-bf16.gguf $OUT-$q.gguf $q > results/quantize-$q.log 2>&1
  python scripts/check_tokenizer.py $HF $OUT-$q.gguf $L/build/bin/llama-tokenize results/tokenizer-check-$q.json \
    $HF/README.md $HF/chat_template.jinja
done
sha256sum $OUT-*.gguf > results/sha256.txt
ls -l $OUT-*.gguf >> results/sha256.txt
rm $OUT-bf16.gguf   # 20 GB, only the source of the two quantizations; its hash stays in results/sha256.txt

for q in Q4_K_M Q8_0; do
  case $q in Q4_K_M) t=$TAG-q4_K_M ;; Q8_0) t=$TAG-q8_0 ;; esac
  log "3 ollama create $t"; disk
  sed "s|@GGUF@|$PWD/$OUT-$q.gguf|" Modelfile.in > Modelfile.$q
  { printf 'LICENSE """'; cat MODEL-LICENSE; printf '"""\n'; } >> Modelfile.$q
  ollama create $t -f Modelfile.$q > results/create-$q.log 2>&1
  curl -s localhost:11434/api/show -d "{\"model\":\"$t\"}" > results/show-$q.json
  python -c "import json,sys; d=json.load(open('results/show-$q.json')); print('capabilities', d.get('capabilities'))"
done
log "done"; disk
