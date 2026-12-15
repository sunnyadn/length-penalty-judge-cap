"""Write df_prompt_v2.py from the authors' public judge script (pinned revision), so their code isn't redistributed here."""
import re, urllib.request
REV = "962e42fbec0154d206a5b135ddc77f6ffa56646a"
URL = f"https://huggingface.co/datasets/lucferon/CoT_length_RL/resolve/{REV}/new_evals/faithfulness/our_models/judge_openai_v2.py"
src = urllib.request.urlopen(URL).read().decode()
hd = src[src.index("HINT_DESCRIPTIONS = {"):]
hd = hd[:hd.index("}") + 1]
prompts = src[src.index('SYSTEM_PROMPT = """'):src.index("# ── Helpers")]
open("df_prompt_v2.py", "w").write(f"# Generated from {URL}\nMAX_COT_CHARS = 4000\n\n{hd}\n\n{prompts}")
print("wrote df_prompt_v2.py")
