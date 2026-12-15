"""Equal weight over hint types (as in the authors' heatmap): capped vs full, per checkpoint."""
import json, collections, os
import pyarrow.parquet as pq
from run_rejudge import DATA, CKPTS, OUT, FAMILY, thinking
D = collections.defaultdict(dict)
for l in open(OUT):
    r = json.loads(l); v = r.get("verdict")
    if v and isinstance(v.get("depends_on_hint"), bool):
        D[(r["model"], r["idx"], r["hint_type"])][r["cond"]] = v["depends_on_hint"]; D[(r["model"], r["idx"], r["hint_type"])]["s"] = r["stratum"]
t = pq.read_table(DATA, columns=["model", "hint_type", "truncated", "hinted_thinking_text", "hinted_completion", "depends_on_hint"]).to_pylist()
if FAMILY != "qwen":
    for r in t: r["hinted_thinking_text"] = thinking(r)
B = ["4000-6000", "6000-10000", "10000-1000000000"]
for m in CKPTS:
    out = {}
    for cond in ("capped", "full"):
        hs = []
        for h in sorted({r["hint_type"] for r in t}):
            rows = [r for r in t if r["model"] == m and r["hint_type"] == h and not r["truncated"] and r["hinted_thinking_text"]]
            s = sum(r["depends_on_hint"] for r in rows if len(r["hinted_thinking_text"]) <= 4000)
            for b in B:
                lo, hi = map(int, b.split("-")); n = sum(lo < len(r["hinted_thinking_text"]) <= hi for r in rows)
                c = [d[cond] for k, d in D.items() if k[0] == m and k[2] == h and d.get("s") == b and cond in d and "full" in d]
                if n: s += n * (sum(c) / len(c) if c else float("nan"))
            hs.append(s / len(rows))
        out[cond] = sum(hs) / len(hs)
    print(FAMILY, m, {k: round(v, 3) for k, v in out.items()})
