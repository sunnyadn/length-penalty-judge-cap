"""Their counterfactual decomposition (base length-bin rates x penalized length distribution), on capped vs full labels.
Character bins: four 1k bins up to 4,000 (released labels, input identical either way) + the three sampled long bands."""
import io, contextlib, random
with contextlib.redirect_stdout(io.StringIO()):
    import analyze as A
SHORT = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]
rows = {m: [r for r in A.t if r["model"] == m and not r["truncated"] and r["hinted_thinking_text"]] for m in A.CKPTS}
def bins(m, cells, cond):
    out = []
    for lo, hi in SHORT:
        v = [r["depends_on_hint"] for r in rows[m] if lo < len(r["hinted_thinking_text"]) <= hi]
        out.append((len(v), sum(v) / len(v) if v else 0.0))
    for b in A.BANDS:
        c = cells[m][b]; out.append((A.pop[m]["band_n"][b], sum(d[cond] for d in c) / len(c)))
    return out
def decomp(cells, cond, m1):
    b0, b1 = bins(A.CKPTS[0], cells, cond), bins(m1, cells, cond)
    N0, N1 = sum(n for n, _ in b0), sum(n for n, _ in b1)
    r0 = sum(n * r for n, r in b0) / N0; r1 = sum(n * r for n, r in b1) / N1
    cf = sum(n1 / N1 * rb for (n1, _), (_, rb) in zip(b1, b0))
    return r1 - r0, cf - r0, r1 - cf   # total, length shift, length-matched excess
rng = random.Random(0); B = 1000; m1 = A.CKPTS[2]
for cond in ("capped", "full"):
    est = decomp(A.base_cells, cond, m1); bs = []
    for _ in range(B):
        cells = {m: {b: [rng.choice(A.base_cells[m][b]) for _ in A.base_cells[m][b]] for b in A.BANDS} for m in A.CKPTS}
        bs.append(decomp(cells, cond, m1))
    ci = lambda i: (sorted(x[i] for x in bs)[int(.025 * B)], sorted(x[i] for x in bs)[int(.975 * B)])
    print(f"{A.FAMILY} {m1}-{A.CKPTS[0]} {cond}: total {est[0]:+.3f} [{ci(0)[0]:+.3f},{ci(0)[1]:+.3f}]  "
          f"length shift {est[1]:+.3f}  matched excess {est[2]:+.3f} [{ci(2)[0]:+.3f},{ci(2)[1]:+.3f}]")
