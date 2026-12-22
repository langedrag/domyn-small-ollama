"""Checks that Ollama's runner builds the same prompt as transformers from the model's chat_template.jinja.

Usage: render_check.py <hf-dir> <runner-url> <out.json>
Ollama 0.40 renders chat prompts in its llama-server runner from the GGUF's embedded chat template
(log: `template selection ... selected=gguf_chat_template`). <runner-url> is that runner (`pgrep -a llama-server`
shows its --port while the model is loaded); its /apply-template returns the prompt. Exit 0 only if every case
matches: the same token ids once the runner has tokenized its prompt (/tokenize, add_special), so a <s> the GGUF's
add_bos_token adds when tokenizing counts as it does for the model. Thinking is switched by "thinking on" in a system
message (the template's own rule), so one case has it.
"""
import json
import sys
import urllib.request

from transformers import AutoTokenizer

CASES = {
    "user": {"messages": [{"role": "user", "content": "Ciao!"}]},
    "system-user": {"messages": [
        {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "What is 2+2?"}]},
    "multi-turn": {"messages": [
        {"role": "user", "content": "My name is Ingrid."},
        {"role": "assistant", "content": "Nice to meet you, Ingrid."},
        {"role": "user", "content": "What is my name?"}]},
    "system-thinking-on": {"messages": [
        {"role": "system", "content": "You are a helpful assistant. thinking on"},
        {"role": "user", "content": "What is 17 × 24?"}]},
}


def runner_prompt(url, case):
    req = urllib.request.Request(url + "/apply-template", json.dumps({"messages": case["messages"]}).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt"]


def runner_ids(url, prompt):
    body = {"content": prompt, "add_special": True, "parse_special": True}
    req = urllib.request.Request(url + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["tokens"]


def main():
    hf_dir, url, out_path = sys.argv[1:]
    tok = AutoTokenizer.from_pretrained(hf_dir)
    results, bad = {}, 0
    for name, case in CASES.items():
        want = tok.apply_chat_template(case["messages"], add_generation_prompt=True, tokenize=False)
        got = runner_prompt(url, case)
        want_ids = tok(want, add_special_tokens=False)["input_ids"]
        got_ids = runner_ids(url, got)
        ok = want_ids == got_ids
        bad += not ok
        results[name] = {"ok": ok, "same_text": want == got, "transformers": want, "runner": got,
                         "transformers_ids": want_ids, "runner_ids": got_ids}
        print(name, "ok" if ok else "DIFFERS")
    json.dump(results, open(out_path, "w"), indent=1, ensure_ascii=False)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
