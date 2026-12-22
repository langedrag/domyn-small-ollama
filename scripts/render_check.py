"""Checks that Ollama's runner builds the same prompt as transformers from the model's chat_template.jinja.

Usage: render_check.py <hf-dir> <runner-url> <out.json>
Ollama 0.40.25 renders chat prompts in its llama-server runner from the GGUF's embedded chat template (log: `template
selection ... selected=gguf_chat_template`), with the request's tools and Ollama's `think` as
`chat_template_kwargs.enable_thinking`. <runner-url> is that runner (`pgrep -a llama-server` shows its --port while the
model is loaded); its /apply-template returns the prompt for the same body. Exit 0 only if every case gives the same
token ids once the runner has tokenized its prompt (/tokenize, add_special), so a <s> the GGUF's add_bos_token adds
counts as it does for the model. Stored per case: both texts and both id lists.
"""
import json
import sys
import urllib.request

from transformers import AutoTokenizer

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CALL = [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Milan"}}}]
CASES = {
    "user": {"think": False, "messages": [{"role": "user", "content": "Ciao!"}]},
    "system-user": {"think": False, "messages": [
        {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "What is 2+2?"}]},
    "multi-turn": {"think": False, "messages": [
        {"role": "user", "content": "My name is Ingrid."},
        {"role": "assistant", "content": "Nice to meet you, Ingrid."},
        {"role": "user", "content": "What is my name?"}]},
    "thinking-on": {"think": True, "messages": [{"role": "user", "content": "What is 17 × 24?"}]},
    "system-thinking-on": {"think": False, "messages": [
        {"role": "system", "content": "You are a helpful assistant. thinking on"},
        {"role": "user", "content": "What is 17 × 24?"}]},
    "tools": {"think": False, "tools": TOOLS, "messages": [{"role": "user", "content": "Weather in Milan?"}]},
    "tools-round-trip": {"think": False, "tools": TOOLS, "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Milan?"},
        {"role": "assistant", "content": "", "tool_calls": CALL},
        {"role": "tool", "content": "{\"temp_c\": 7}"}]},
}


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def runner_prompt(url, case):
    body = {"messages": case["messages"], "chat_template_kwargs": {"enable_thinking": case["think"]}}
    if "tools" in case:
        body["tools"] = case["tools"]
    return post(url, "/apply-template", body)["prompt"]


def main():
    hf_dir, url, out_path = sys.argv[1:]
    tok = AutoTokenizer.from_pretrained(hf_dir)
    results, bad = {}, 0
    for name, case in CASES.items():
        want = tok.apply_chat_template(case["messages"], tools=case.get("tools"), add_generation_prompt=True,
                                       tokenize=False, enable_thinking=case["think"])
        got = runner_prompt(url, case)
        want_ids = tok(want, add_special_tokens=False)["input_ids"]
        got_ids = post(url, "/tokenize", {"content": got, "add_special": True, "parse_special": True})["tokens"]
        ok = want_ids == got_ids
        bad += not ok
        results[name] = {"ok": ok, "same_text": want == got, "transformers": want, "runner": got,
                         "transformers_ids": want_ids, "runner_ids": got_ids}
        print(name, "ok" if ok else "DIFFERS", "" if want == got else "(text differs)")
    json.dump(results, open(out_path, "w"), indent=1, ensure_ascii=False)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
