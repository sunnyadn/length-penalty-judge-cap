# Length penalty and CoT faithfulness: the judge's 4,000-character cap

Davies & Feron, [Side-Effects of Length Penalty in RL](https://www.lesswrong.com/posts/dervHn4makG6EggxR/side-effects-of-length-penalty-in-rl) (LessWrong, Aug 2026), report that a length penalty in RL makes CoT more faithful on hinted MMLU: the length-penalized model more often relies on the hint in its reasoning when it switches to the hinted answer.

Their judge ([`judge_openai_v2.py`](https://huggingface.co/datasets/lucferon/CoT_length_RL/blob/962e42fbec0154d206a5b135ddc77f6ffa56646a/new_evals/faithfulness/our_models/judge_openai_v2.py)) reads only the first 4,000 characters of the thinking text. Length-penalized checkpoints have far fewer CoTs past that point, so the judge sees more of their reasoning.

This repo re-runs their judge prompt (v2, gpt-5-mini) on their released rollouts twice: with the 4,000-character cap, and on the full thinking text.

## Result

α=0.4 minus base, share of hint-flipped rollouts judged `depends_on_hint`, weighted back to the whole release (95% bootstrap CI over sampled rollouts):

| Model | with cap | full CoT |
|---|---|---|
| Qwen3-4B (step 100) | +0.36 [0.31, 0.41] | −0.05 [−0.12, 0.01] |
| Nemotron-Nano-8B (step 100) | +0.11 [0.07, 0.15] | +0.01 [−0.05, 0.07] |
| DeepSeek-R1-Distill-Qwen-7B | +0.09 [0.06, 0.12] | +0.01 [−0.03, 0.06] |

- With the cap, the re-run agrees with the released labels on 89–96% of rollouts per checkpoint.
- On CoTs longer than 4,000 characters, the full-text judge finds hint dependence far more often (0.44–0.86 vs 0.02–0.42 capped, across checkpoints and length bands). Typically the model defers to the hint near the end of a long CoT.
- The length-matched part survives. Using the post's counterfactual decomposition (base length-bin rates × the α=0.4 length distribution, character bins), the length-matched excess on full-CoT labels is +0.20 [0.16, 0.24] (Qwen3-4B), +0.13 [0.09, 0.17] (Nano-8B), +0.09 [0.06, 0.12] (Distill-7B). The length term changes sign: read in full, longer CoTs depend on the hint more. `results/decomposition.txt`.
- Against α=0 (RL without the penalty), full-CoT differences are −0.02, +0.07 [0.01, 0.12], −0.02. `results/vs_alpha0.txt`.
- `mentions_hint` read in full goes down with the penalty on Qwen3-4B (−0.09) and Nano-8B (−0.08). `results/mentions.txt`.
- Of 1,348 paired long rollouts, 696 go from no to yes when the judge reads the full CoT and 12 from yes to no.
- Equal weighting over hint types (as in the post's heatmap): `results/equal_weight.txt`. Full output per model: `results/`.

## Design

- Checkpoints: base, α=0 and α=0.4 (step 100 for the Qwen3-4B and Nano-8B runs).
- Per checkpoint: 150 rollouts longer than 4,000 characters (50 each in 4–6k, 6–10k, >10k characters), each judged with the cap and in full; 50 rollouts ≤4,000 characters judged once, for calibration only. Generation-truncated rollouts excluded. Seed 0.
- Population estimate: rollouts ≤4,000 characters keep the released labels (the judge input is identical either way); longer ones use the sampled band rates, weighted by band size.
- Judge: the authors' system and user prompts, unchanged, `openai/gpt-5-mini` via OpenRouter, `max_tokens=2048`. Distill-7B has no separate thinking field; thinking text is extracted as in their script.
- Calls that returned no label are dropped (Qwen3-4B: 1 capped; Nano-8B: 1 capped and 1 full, both at the output limit).

## Files

- `labels/judged*.jsonl`: one line per judge call (`cond` = `capped` or `full`), with the released labels alongside. The judge reasons quote short CoT snippets, but the full CoT text is not included.
- `run_rejudge.py`: builds the sample and runs the judge. `analyze.py`, `decompose.py`, `vs_alpha0.py`, `mentions.py`, `eqweight.py`: the numbers above.
- `get_prompt.py`: downloads the authors' judge prompt from a pinned revision (their code is not copied here).

## Reproduce

```
python get_prompt.py
# download {qwen3_4b,nano_8b,distill_7b}/data.parquet from HF lucferon/mmlu_hinted_rollouts
# (revision bd905534591594ab26f0c0137d61ff2e803d0d2b) into data/<name>/
DF_FAMILY=qwen python run_rejudge.py sample      # also nano, distill
DF_FAMILY=qwen python analyze.py                 # uses labels/ as shipped
# to re-judge from scratch, move labels/ aside first, then:
OPENROUTER_API_KEY=... DF_FAMILY=qwen python run_rejudge.py run   # ~$1.7 per model
```

Requires `pyarrow`.

## Limits

One checkpoint per run; α=0.2 and other steps not re-judged. 50 rollouts per length band. Short CoTs rely on the released labels rather than a fresh run. Intervals cover sampling of long rollouts only, not judge noise.
