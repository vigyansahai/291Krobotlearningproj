"""Training data from Qwen3-1.7B's own correct answers, for problems 0.6B mostly fails.

Uses the pass@16 samples of job 569214 (results/math_full/569214, git-ignored). Takes 985 train_ready problems that
1.7B solves at least once (all have 0.6B pass rate < 50%), preferring those in splits/train_rewrite.jsonl, and one
random correct, uncut sample of each. Writes rewrites/qwen17_correct.jsonl and splits/train_qwen17.jsonl.
"Correct" means the final answer; the steps are not checked.
"""
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

from student.encode import encode_prompt, load_tokenizer

ready = {r["id"]: r for r in map(json.loads, open("splits/train_ready.jsonl"))}
rewrite_ids = {json.loads(line)["id"] for line in open("splits/train_rewrite.jsonl")}
tok = load_tokenizer(Path("models/Qwen3-0.6B"), local_files_only=True)

good = defaultdict(list)  # id -> correct samples short enough to train on
for path in sorted(glob.glob("results/math_full/569214/*.jsonl")):
    for r in map(json.loads, open(path)):
        if r["id"] in ready and r["correct"] and not r["truncated"] and r["n_tokens"] < 3000:
            good[r["id"]].append(r)

rng = random.Random(0)
chosen = {}
for i in sorted(good):
    samples = sorted(good[i], key=lambda r: r["sample"])
    rng.shuffle(samples)
    prompt = len(encode_prompt(tok, ready[i]["question"], add_instruction=True)["input_ids"])
    fits = next((r for r in samples if prompt + len(tok(r["response"]).input_ids) + 5 <= 3072), None)
    if fits:
        chosen[i] = fits

ids = [i for i in chosen if i in rewrite_ids]
others = [i for i in chosen if i not in rewrite_ids]
rng.shuffle(others)
ids = set(ids + others[:985 - len(ids)])
print(f"{len(good)} problems have a correct 1.7B sample, {len(chosen)} short enough; took {len(ids)}, "
      f"{len(ids & rewrite_ids)} shared with train_rewrite")

with open("splits/train_qwen17.jsonl", "w") as f:
    f.writelines(line for line in open("splits/train_ready.jsonl") if json.loads(line)["id"] in ids)
with open("rewrites/qwen17_correct.jsonl", "w") as f:
    for i, row in ready.items():
        if i in ids:
            f.write(json.dumps({**{k: row[k] for k in ("id", "subject", "level", "question", "gold")},
                                "format": "qwen17", "model": "Qwen3-1.7B", "sample": chosen[i]["sample"],
                                "solution": chosen[i]["response"], "correct": True}) + "\n")
