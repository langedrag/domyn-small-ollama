"""Functional tests of an Ollama model through /api/chat; stores every full response.

Usage: smoke_test.py <ollama-url> <model> <out.json>
Checks: clean stop, multi-turn recall, a tool call. Stored for reading only: system prompt, eight languages,
thinking on (system directive and Ollama's think), code (never run). Model's defaults (num_ctx from the Modelfile), seed 42.
"""
import json
import sys
import urllib.request

STRAY = ("<extra_id_0>", "<extra_id_1>", "</s>", "<s>", "<think>", "</think>", "<tool_call>")
Q = {"en": "What is the capital of Finland? Answer in one sentence.",
     "fi": "Mikä on Suomen pääkaupunki? Vastaa yhdellä lauseella.",
     "de": "Was ist die Hauptstadt von Finnland? Antworte in einem Satz.",
     "fr": "Quelle est la capitale de la Finlande ? Réponds en une phrase.",
     "it": "Qual è la capitale della Finlandia? Rispondi con una frase.",
     "pl": "Jaka jest stolica Finlandii? Odpowiedz jednym zdaniem.",
     "nb": "Hva er hovedstaden i Finland? Svar med én setning.",
     "sv": "Vad är Finlands huvudstad? Svara med en mening."}


def chat(url, model, messages, **kw):
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"seed": 42, "num_predict": 4096}, **kw}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


def clean(r):
    c = r["message"].get("content", "")
    return r.get("done_reason") == "stop" and c.strip() != "" and not any(s in c for s in STRAY)


def main():
    url, model, out = sys.argv[1:]
    u = lambda t: [{"role": "user", "content": t}]
    tests = {}

    def run(name, check, messages, **kw):
        r = chat(url, model, messages, **kw)
        ok = check(r) if check else None
        tests[name] = {"ok": ok, "request": {"messages": messages, **kw}, "response": r}
        print(name, {True: "ok", False: "FAIL", None: "stored"}[ok], r.get("done_reason"), r.get("eval_count"))

    run("multi-turn", lambda r: clean(r) and "Ingrid" in r["message"]["content"],
        [{"role": "user", "content": "My name is Ingrid."},
         {"role": "assistant", "content": "Nice to meet you, Ingrid!"},
         {"role": "user", "content": "What is the weather like on Mars?"},
         {"role": "assistant", "content": "Cold and dusty, around -60 °C on average."},
         {"role": "user", "content": "What is my name?"}])
    run("system", None, [{"role": "system", "content": "Always answer in French."},
                         {"role": "user", "content": "What is 2+2?"}])
    for lang, q in Q.items():
        run("lang-" + lang, clean, u(q))
    run("thinking-system", None, [{"role": "system", "content": "You are a helpful assistant. thinking on"},
                                  {"role": "user", "content": "What is 17 × 24?"}])
    run("thinking-think", None, u("What is 17 × 24?"), think=True)
    run("tool-call", lambda r: bool(r["message"].get("tool_calls")) and
        r["message"]["tool_calls"][0]["function"]["name"] == "get_weather",
        u("What is the weather in Milan right now?"), tools=[{"type": "function", "function": {
            "name": "get_weather", "description": "Current weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])
    run("code", None, u("Write a Python function that returns the n-th Fibonacci number."))
    ps = json.loads(urllib.request.urlopen(url + "/api/ps", timeout=30).read())
    fails = [k for k, v in tests.items() if v["ok"] is False]
    json.dump({"model": model, "fails": fails, "ps": ps, "tests": tests}, open(out, "w"), indent=1,
              ensure_ascii=False)
    print("ps:", [(m["name"], m.get("size"), m.get("size_vram"), m.get("context_length")) for m in ps["models"]])
    print("FAILS:", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
