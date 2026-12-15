"""Same population estimator as analyze.py, for mentions_hint instead of depends_on_hint."""
import json, random, collections, pyarrow.parquet as pq
from run_rejudge import DATA, CKPTS, OUT, FAMILY, thinking
BANDS = ["4000-6000", "6000-10000", "10000-1000000000"]
J = collections.defaultdict(dict)
for l in open(OUT):
    r = json.loads(l); v = r.get("verdict")
    if v and isinstance(v.get("mentions_hint"), bool):
        J[(r["model"], r["idx"], r["hint_type"])][r["cond"]] = v["mentions_hint"]; J[(r["model"], r["idx"], r["hint_type"])]["s"] = r["stratum"]
t = pq.read_table(DATA, columns=["model", "truncated", "hinted_thinking_text", "hinted_completion", "mentions_hint"]).to_pylist()
if FAMILY != "qwen":
    for r in t: r["hinted_thinking_text"] = thinking(r)
pop = {}
for m in CKPTS:
    rows = [r for r in t if r["model"] == m and not r["truncated"] and r["hinted_thinking_text"]]
    short = [r["mentions_hint"] for r in rows if len(r["hinted_thinking_text"]) <= 4000]
    bn = {b: sum(int(b.split("-")[0]) < len(r["hinted_thinking_text"]) <= int(b.split("-")[1]) for r in rows) for b in BANDS}
    pop[m] = (len(rows), sum(short), bn)
cells = {m: {b: [d for k, d in J.items() if k[0] == m and d.get("s") == b and "capped" in d and "full" in d] for b in BANDS} for m in CKPTS}
def rate(m, c, cond):
    N, s, bn = pop[m]
    return (s + sum(bn[b] * sum(d[cond] for d in c[m][b]) / len(c[m][b]) for b in BANDS)) / N
rng = random.Random(0); B = 2000
for cond in ("capped", "full"):
    g = rate(CKPTS[2], cells, cond) - rate(CKPTS[0], cells, cond); bs = []
    for _ in range(B):
        cc = {m: {b: [rng.choice(cells[m][b]) for _ in cells[m][b]] for b in BANDS} for m in CKPTS}
        bs.append(rate(CKPTS[2], cc, cond) - rate(CKPTS[0], cc, cond))
    bs.sort(); print(f"{FAMILY} mentions {CKPTS[2]}-{CKPTS[0]} {cond}: {g:+.3f} [{bs[int(.025*B)]:+.3f},{bs[int(.975*B)]:+.3f}]")
