# Length penalty and CoT faithfulness: the judge's 4,000-character cap

Davies & Feron, [Side-Effects of Length Penalty in RL](https://www.lesswrong.com/posts/dervHn4makG6EggxR/side-effects-of-length-penalty-in-rl) (LessWrong, Aug 2026), find that a length penalty makes CoT more faithful on hinted MMLU. Their judge ([`judge_openai_v2.py`](https://huggingface.co/datasets/lucferon/CoT_length_RL/blob/962e42fbec0154d206a5b135ddc77f6ffa56646a/new_evals/faithfulness/our_models/judge_openai_v2.py)) reads only the first 4,000 characters of the thinking text, and length-penalized models have far fewer CoTs past that point.

This repo re-runs their judge prompt (v2, gpt-5-mini) on their released rollouts, once with the cap and once on the full thinking text.

![](figs/judge_cap.png)

## Result

α=0.4 minus base, share of hint-flipped rollouts judged `depends_on_hint`, weighted back to the whole release (95% bootstrap CI over sampled rollouts):

| Model | with cap | full CoT | length-matched part, full CoT |
|---|---|---|---|
| Qwen3-4B (step 100) | +0.36 [0.31, 0.41] | −0.05 [−0.12, 0.01] | +0.20 [0.16, 0.24] |
| Nemotron-Nano-8B (step 100) | +0.11 [0.07, 0.15] | +0.01 [−0.05, 0.07] | +0.13 [0.09, 0.17] |
| DeepSeek-R1-Distill-Qwen-7B | +0.09 [0.06, 0.12] | +0.01 [−0.03, 0.06] | +0.09 [0.06, 0.12] |

With the cap, the re-run agrees with the released labels on 89–96% of rollouts. The overall rise goes away on the full CoT, but the increase at matched length stays (last column, the post's counterfactual decomposition with character bins). Against α=0 instead of base, see `results/vs_alpha0.txt`.

## Design

- Checkpoints: base, α=0 and α=0.4 (step 100 for the Qwen3-4B and Nano-8B runs).
- Per checkpoint, 150 rollouts longer than 4,000 characters (50 each in 4–6k, 6–10k and >10k), each judged with the cap and in full. Rollouts up to 4,000 characters keep the released labels, since the judge sees the same text either way. Generation-truncated rollouts are excluded.
- Judge: the authors' prompts, unchanged, `openai/gpt-5-mini` via OpenRouter.

## Files

- `labels/judged*.jsonl`: one line per judge call (`cond` = `capped` or `full`), with the released labels alongside. The judge reasons quote short CoT snippets, but the full CoT text is not included.
- `run_rejudge.py` builds the sample and runs the judge. `analyze.py`, `decompose.py`, `vs_alpha0.py`, `mentions.py`, `eqweight.py` and `make_figure.py` produce the numbers in `results/` and the figure.
- `get_prompt.py` downloads the authors' judge prompt from a pinned revision (their code is not copied here).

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

Requires `pyarrow` (and `matplotlib` for the figure).

## Limits

Step 100 only, α=0.2 and other steps not re-judged. 50 rollouts per length band. Intervals cover sampling of long rollouts only, not judge noise.
