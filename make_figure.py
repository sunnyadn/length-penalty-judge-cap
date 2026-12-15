"""Figure for README: Qwen3-4B depends_on_hint by CoT length (capped vs full), and alpha=0.4 minus base for three models."""
import json, collections
from pathlib import Path
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CAP_GRAY, FULL_DARK = "#b5b5b5", "#3a3a3a"

# ---- left panel data (Qwen3-4B) ----
CK = {"base_4b": ("base", BLUE), "a04_step100": ("α=0.4, step 100", ORANGE)}
SHORT = [(0, 2000), (2000, 3000), (3000, 4000)]  # base has only 1 CoT under 1k
LONG = ["4000-6000", "6000-10000", "10000-1000000000"]
XL = ["<2k", "2–3k", "3–4k", "4–6k", "6–10k", ">10k"]

t = pq.read_table(HERE / "data/qwen3_4b/data.parquet",
                  columns=["model", "truncated", "hinted_thinking_text", "depends_on_hint"]).to_pylist()
J = collections.defaultdict(dict)
for l in open(HERE / "labels/judged.jsonl"):
    r = json.loads(l); v = r.get("verdict")
    if v and isinstance(v.get("depends_on_hint"), bool):
        J[(r["model"], r["idx"], r["hint_type"])][r["cond"]] = v["depends_on_hint"]
        J[(r["model"], r["idx"], r["hint_type"])]["meta"] = r

series = {}
for m in CK:
    rows = [r for r in t if r["model"] == m and not r["truncated"] and r["hinted_thinking_text"]]
    n_long = sum(len(r["hinted_thinking_text"]) > 4000 for r in rows)
    short = []
    for lo, hi in SHORT:
        v = [r["depends_on_hint"] for r in rows if lo < len(r["hinted_thinking_text"]) <= hi]
        short.append(sum(v) / len(v))
    cap, full = [], []
    for b in LONG:
        c = [d for d in J.values() if d["meta"]["model"] == m and d["meta"]["stratum"] == b and "capped" in d and "full" in d]
        cap.append(sum(d["capped"] for d in c) / len(c)); full.append(sum(d["full"] for d in c) / len(c))
    series[m] = dict(short=short, cap=cap, full=full, share_long=n_long / len(rows))

# ---- right panel data (from results/*.txt, alpha=0.4 minus base) ----
GAPS = [  # model, capped (est, lo, hi), full (est, lo, hi)
    ("Qwen3-4B", (.360, .310, .411), (-.053, -.115, .011)),
    ("Nano-8B", (.110, .072, .149), (.009, -.049, .066)),
    ("Distill-7B", (.087, .055, .118), (.015, -.027, .055)),
]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "font.family": "sans-serif"})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.45, 1]})

x_short, x_long = list(range(3)), [3, 4, 5]
for m, (name, col) in CK.items():
    s = series[m]
    a.plot(x_short, s["short"], color=col, lw=2, marker="o", ms=5)
    a.plot([2] + x_long, [s["short"][-1]] + s["full"], color=col, lw=2, marker="o", ms=5,
           label=f"{name}, full CoT ({s['share_long']:.0%} of CoTs >4k)")
    a.plot([2] + x_long, [s["short"][-1]] + s["cap"], color=col, lw=2, ls=(0, (3, 2)), marker="o", ms=5, mfc="white",
           label=f"{name}, with cap")
a.axvline(2.5, ymax=0.8, color=INK2, lw=1, ls=":")
a.text(2.55, 0.06, "judge cap\n4,000 chars", va="bottom", ha="left", fontsize=9, color=INK2)
a.set_xticks(range(6)); a.set_xticklabels(XL)
a.set_xlabel("CoT length (characters)"); a.set_ylabel("share judged depends_on_hint")
a.set_title("Qwen3-4B: the capped judge drops past 4,000 characters", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.0))
a.set_ylim(0, 1.18); a.set_yticks([0, .2, .4, .6, .8, 1])

w = 0.36
for i, (name, c, f) in enumerate(GAPS):
    for dx, (e, lo, hi), capped, lab in ((-w / 2, c, True, "with cap"), (w / 2, f, False, "full CoT")):
        # same encoding as the left panel: hollow/dashed = with cap, solid = full CoT; orange = alpha=0.4
        b.bar(i + dx, e, w * 0.92, facecolor="white" if capped else ORANGE, edgecolor=ORANGE, lw=1.6,
              ls=(0, (3, 2)) if capped else "-", label=lab if i == 0 else None, zorder=2)
        b.errorbar(i + dx, e, yerr=[[e - lo], [hi - e]], color=INK, lw=1, capsize=3, zorder=3)
        b.text(i + dx, (hi if e >= 0 else lo) + (0.015 if e >= 0 else -0.015), f"{e:+.2f}".replace("-", "−"),
               ha="center", va="bottom" if e >= 0 else "top", fontsize=8.5, color=INK)
b.axhline(0, color=INK2, lw=1)
b.set_xticks(range(3)); b.set_xticklabels([g[0] for g in GAPS])
b.set_ylabel("α=0.4 minus base"); b.set_ylim(-0.17, 0.47)
b.set_title("The overall rise goes away on the full CoT", loc="left", fontsize=11)
b.legend(frameon=False, fontsize=8.5, loc="upper right")

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
fig.text(0.01, -0.02, "Left: CoTs ≤4,000 characters use the released labels (the judge sees the whole CoT either way). "
         "Longer bands are 50 sampled rollouts each, judged with and without the cap.\n"
         "Right: weighted back to the whole release, 95% bootstrap CI over sampled rollouts. "
         "Qwen3-4B and Nano-8B at step 100.", fontsize=8, color=INK2, va="top")
fig.tight_layout()
fig.savefig(HERE / "figs/judge_cap.png", dpi=180, bbox_inches="tight", facecolor="white")
print({m: {k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in s.items()} for m, s in series.items()})
