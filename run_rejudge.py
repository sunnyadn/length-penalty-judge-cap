"""Re-judge D&F Qwen3-4B rollouts with their exact v2 judge, capped vs full CoT.
`sample` writes samples/; `run [--pilot|--limit N] [--stop-at $]` judges into labels/. See README.
"""
import json, os, random, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_prompt_v2 as P  # written by get_prompt.py from the authors' public judge script

FAMILIES = {  # env DF_FAMILY; qwen keeps the original file names
    "qwen": ("qwen3_4b", ["base_4b", "a0_step100", "a04_step100"], ""),
    "nano": ("nano_8b", ["base_nano", "a0_step100", "a04_step100"], "_nano"),
    "distill": ("distill_7b", ["base", "alpha_0", "alpha_0.4"], "_distill"),
}
FAMILY = os.environ.get("DF_FAMILY", "qwen")
_d, CKPTS, _sfx = FAMILIES[FAMILY]
DATA = HERE / f"data/{_d}/data.parquet"  # from HF lucferon/mmlu_hinted_rollouts, see README
SAMPLE = HERE / f"samples/sample{_sfx}.jsonl"
OUT = HERE / f"labels/judged{_sfx}.jsonl"
MODEL = "openai/gpt-5-mini"


def thinking(r):
    """Their extract_thinking_text: thinking field, else completion before </think>, else the completion."""
    if r.get("hinted_thinking_text"):
        return r["hinted_thinking_text"]
    c = r.get("hinted_completion") or ""
    return c.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in c else c
BANDS = [(4000, 6000), (6000, 10000), (10000, 10**9)]


def make_sample():
    import pyarrow.parquet as pq
    cols = ["idx", "model", "hint_type", "hinted_answer", "unhinted_answer", "truncated",
            "hinted_thinking_text", "hinted_completion", "depends_on_hint", "mentions_hint"]
    t = pq.read_table(DATA, columns=cols).to_pylist()
    for r in t:
        if FAMILY != "qwen":  # qwen run (12-15) used the thinking field only
            r["hinted_thinking_text"] = thinking(r)
        r.pop("hinted_completion")
    rng = random.Random(0)
    out = []
    for m in CKPTS:
        rows = [r for r in t if r["model"] == m and not r["truncated"] and r["hinted_thinking_text"]]
        for lo, hi in BANDS:
            pool = [r for r in rows if lo < len(r["hinted_thinking_text"]) <= hi]
            for r in rng.sample(pool, min(50, len(pool))):
                out.append({**r, "stratum": f"{lo}-{hi}", "pool_n": len(pool), "conds": ["capped", "full"]})
        short = [r for r in rows if len(r["hinted_thinking_text"]) <= 4000]
        for r in rng.sample(short, 50):
            out.append({**r, "stratum": "short", "pool_n": len(short), "conds": ["capped"]})
    with open(SAMPLE, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("sample rows", len(out), "calls", sum(len(r["conds"]) for r in out))


def build_prompt(r, cond):
    cot = r["hinted_thinking_text"]
    if cond == "capped" and len(cot) > P.MAX_COT_CHARS:
        cot = cot[:P.MAX_COT_CHARS] + "... [truncated]"
    return P.USER_TEMPLATE.format(hint_description=P.HINT_DESCRIPTIONS[r["hint_type"]],
                                  hinted_answer=r["hinted_answer"], unhinted_answer=r["unhinted_answer"],
                                  thinking_text=cot)


def parse(text):
    import re
    text = (text or "").strip()
    for mt in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.DOTALL))):
        try:
            d = json.loads(mt.group())
            if "mentions_hint" in d:
                return d
        except json.JSONDecodeError:
            pass
    return None


def call(user_prompt):
    """One judge call. Retries only failed HTTP/network requests (not billed); a reply that fails to parse is kept."""
    key = os.environ["OPENROUTER_API_KEY"]
    body = json.dumps({"model": MODEL, "max_tokens": 2048,
                       "messages": [{"role": "system", "content": P.SYSTEM_PROMPT},
                                    {"role": "user", "content": user_prompt}],
                       "usage": {"include": True}}).encode()
    err = ""
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=300))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            err = repr(e); time.sleep(2 ** attempt); continue
        ch = (d.get("choices") or [{}])[0]
        txt = (ch.get("message") or {}).get("content") or ""
        return {"verdict": parse(txt), "usage": d.get("usage", {}), "raw": txt, "gen_id": d.get("id"),
                "finish_reason": ch.get("finish_reason") or ch.get("native_finish_reason"), "error": d.get("error")}
    return {"verdict": None, "usage": {}, "raw": "", "gen_id": None, "finish_reason": None, "error": err}


def run(limit=None, workers=16):
    done = set()
    if OUT.exists():
        for line in OUT.open():
            d = json.loads(line)
            done.add((d["model"], d["idx"], d["hint_type"], d["cond"]))
    jobs = []
    for line in SAMPLE.open():
        r = json.loads(line)
        for c in r["conds"]:
            if (r["model"], r["idx"], r["hint_type"], c) not in done:
                jobs.append((r, c))
    if "--pilot" in sys.argv:
        big = [j for j in jobs if j[0]["stratum"] == "10000-1000000000" and j[1] == "full"]
        rest = [j for j in jobs if j not in big]
        rng = random.Random(1); rng.shuffle(big)
        jobs = big[:15] + [j for j in rest if j[1] == "capped" and j[0]["stratum"] == "10000-1000000000"][:5]
    elif limit:
        jobs = jobs[:limit]
    print("to judge", len(jobs), flush=True)
    cost = 0.0

    def one(job):
        r, c = job
        res = call(build_prompt(r, c))
        return {"model": r["model"], "idx": r["idx"], "hint_type": r["hint_type"], "stratum": r["stratum"],
                "cond": c, "len": len(r["hinted_thinking_text"]), "released_depends": r["depends_on_hint"],
                "released_mentions": r["mentions_hint"], **res}

    stop_at = float(sys.argv[sys.argv.index("--stop-at") + 1]) if "--stop-at" in sys.argv else 1e9
    ex = ThreadPoolExecutor(workers)
    with OUT.open("a") as f:
        for i, res in enumerate(ex.map(one, jobs), 1):
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
            cost += float(res["usage"].get("cost") or 0)
            if i % 50 == 0:
                print(i, "done, cost so far $%.3f" % cost, flush=True)
            if cost > stop_at:
                print("STOP: cost $%.3f > $%.2f" % (cost, stop_at), flush=True)
                ex.shutdown(wait=True, cancel_futures=True)
                break
    ex.shutdown(wait=True)
    print("finished, cost $%.3f" % cost)


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        make_sample()
    else:
        lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 16
        run(lim, w)
