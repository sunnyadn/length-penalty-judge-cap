"""Analyze judged.jsonl: calibration (capped vs released), per-band capped/full rates, population-weighted rates, gap change with bootstrap CI."""
import json, random, collections
from pathlib import Path
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
import os, sys
sys.path.insert(0, str(HERE))
from run_rejudge import DATA, CKPTS, OUT, FAMILY, thinking
BANDS = ["4000-6000", "6000-10000", "10000-1000000000"]

rs = [json.loads(l) for l in open(OUT)]
key = lambda r: (r["model"], r["idx"], r["hint_type"])
J = collections.defaultdict(dict)
fails = collections.Counter(); calls = collections.Counter(); cost = 0.0
for r in rs:
    calls[r["cond"]] += 1; cost += float((r.get("usage") or {}).get("cost") or 0)
    v = r.get("verdict")
    if r.get("finish_reason") == "length": fails[(r["cond"], "length")] += 1
    if not v or not isinstance(v.get("depends_on_hint"), bool): fails[(r["cond"], "no_label")] += 1; continue
    J[key(r)][r["cond"]] = v["depends_on_hint"]
    J[key(r)]["meta"] = r
print("calls", dict(calls), "failures", dict(fails))

# population (same filter as sample)
t = pq.read_table(DATA, columns=["model", "truncated", "hinted_thinking_text", "hinted_completion", "depends_on_hint"]).to_pylist()
if FAMILY != "qwen":
    for r in t:
        r["hinted_thinking_text"] = thinking(r)
pop = {}
for m in CKPTS:
    rows = [r for r in t if r["model"] == m and not r["truncated"] and r["hinted_thinking_text"]]
    short = [r["depends_on_hint"] for r in rows if len(r["hinted_thinking_text"]) <= 4000]
    bands = {}
    for b in BANDS:
        lo, hi = map(int, b.split("-"))
        bands[b] = [r["depends_on_hint"] for r in rows if lo < len(r["hinted_thinking_text"]) <= hi]
    pop[m] = dict(N=len(rows), short_n=len(short), short_rate=sum(short) / len(short),
                  band_n={b: len(v) for b, v in bands.items()}, band_rel={b: sum(v) / len(v) for b, v in bands.items()},
                  released=sum(r["depends_on_hint"] for r in rows) / len(rows))

# calibration
agree = collections.Counter(); tot = collections.Counter()
for k, d in J.items():
    if "capped" in d:
        m = d["meta"]["model"]; tot[m] += 1; agree[m] += d["capped"] == d["meta"]["released_depends"]
print("\nCalibration: our capped run vs released label")
for m in CKPTS:
    cap = [d["capped"] for d in J.values() if d["meta"]["model"] == m and "capped" in d]
    rel = [d["meta"]["released_depends"] for d in J.values() if d["meta"]["model"] == m and "capped" in d]
    print(f"  {m}: agreement {agree[m]}/{tot[m]} = {agree[m]/tot[m]:.2f}; rate ours {sum(cap)/len(cap):.2f} vs released {sum(rel)/len(rel):.2f}")

def cell(m, b):
    return [d for d in J.values() if d["meta"]["model"] == m and d["meta"]["stratum"] == b and "capped" in d and "full" in d]

print("\nPer band (sampled long CoTs, paired): released / ours capped / ours full")
for m in CKPTS:
    for b in BANDS:
        c = cell(m, b)
        if c:
            print(f"  {m} {b}: n={len(c)} released {sum(d['meta']['released_depends'] for d in c)/len(c):.2f}"
                  f"  capped {sum(d['capped'] for d in c)/len(c):.2f}  full {sum(d['full'] for d in c)/len(c):.2f}")

def popw(m, cells, cond):
    p = pop[m]; s = p["short_n"] * p["short_rate"]
    for b in BANDS:
        s += p["band_n"][b] * sum(d[cond] for d in cells[b]) / len(cells[b])
    return s / p["N"]

base_cells = {m: {b: cell(m, b) for b in BANDS} for m in CKPTS}
est = {m: (popw(m, base_cells[m], "capped"), popw(m, base_cells[m], "full")) for m in CKPTS}
print("\nPopulation-weighted depends rate (short CoTs: released labels; long: our judge)")
for m in CKPTS:
    print(f"  {m}: released {pop[m]['released']:.3f} | capped {est[m][0]:.3f} | full {est[m][1]:.3f} | share >4k {1-pop[m]['short_n']/pop[m]['N']:.2f}")

rng = random.Random(0); B = 2000
def gaps(cells):
    out = {}
    for m in CKPTS[1:]:
        out[m] = tuple(popw(m, cells[m], c) - popw(CKPTS[0], cells[CKPTS[0]], c) for c in ("capped", "full"))
    return out
g0 = gaps(base_cells); boots = collections.defaultdict(list)
for _ in range(B):
    cells = {m: {b: [rng.choice(base_cells[m][b]) for _ in base_cells[m][b]] for b in BANDS} for m in CKPTS}
    g = gaps(cells)
    for m, (c, f) in g.items():
        boots[m].append((c, f, f - c))
print(f"\nGap vs {CKPTS[0]} (capped -> full), change, 95% bootstrap CI over sampled long rows")
for m, (c, f) in g0.items():
    q = lambda i: sorted(x[i] for x in boots[m])
    lo = lambda i: q(i)[int(.025 * B)]; hi = lambda i: q(i)[int(.975 * B)]
    print(f"  {m}: capped {c:+.3f} [{lo(0):+.3f},{hi(0):+.3f}]  full {f:+.3f} [{lo(1):+.3f},{hi(1):+.3f}]  change {f-c:+.3f} [{lo(2):+.3f},{hi(2):+.3f}]")
