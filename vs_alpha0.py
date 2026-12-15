"""α=0.4 minus α=0 (RL without the penalty), capped and full, same estimator and bootstrap as analyze.py."""
import io, contextlib, random, collections
with contextlib.redirect_stdout(io.StringIO()):
    import analyze as A
rng = random.Random(0); B = 2000
c0, c1 = A.CKPTS[1], A.CKPTS[2]
def gap(cells, cond): return A.popw(c1, cells[c1], cond) - A.popw(c0, cells[c0], cond)
base = A.base_cells
bt = collections.defaultdict(list)
for _ in range(B):
    cells = {m: {b: [rng.choice(base[m][b]) for _ in base[m][b]] for b in A.BANDS} for m in (c0, c1)}
    for cond in ("capped", "full"): bt[cond].append(gap(cells, cond))
for cond in ("capped", "full"):
    q = sorted(bt[cond]); print(f"{A.FAMILY} {c1} - {c0} {cond}: {gap(base, cond):+.3f} [{q[int(.025*B)]:+.3f}, {q[int(.975*B)]:+.3f}]")
