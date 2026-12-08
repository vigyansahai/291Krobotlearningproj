"""Write Qwen3-0.6B's 16 attempts at the test problems to teacher_outputs/student_samples.jsonl, for viewer.html.

    python export_samples.py          # the 3 problems `teacher.py --n 3` picks

Needs the raw pass@16 responses (job 569213), which are only on the cluster.
"""
import argparse
import json
import random
from pathlib import Path

JOB = Path("results/math_full/569213")

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

rows = [json.loads(line) for line in open("splits/train_pool.jsonl")]
random.Random(args.seed).shuffle(rows)  # same selection as teacher.py
ids = {r["id"] for r in rows[:args.n]}
samples = [r for p in JOB.glob("Qwen3-0.6B_shard*.jsonl") for r in map(json.loads, p.open()) if r["id"] in ids]
assert len(samples) == 16 * len(ids), f"expected 16 samples for each of {len(ids)} problems, got {len(samples)}"

out = Path("teacher_outputs/student_samples.jsonl")
keys = ("id", "sample", "response", "correct", "truncated", "n_tokens")
with out.open("w") as f:
    for r in sorted(samples, key=lambda r: (r["id"], r["sample"])):
        f.write(json.dumps({k: r[k] for k in keys}) + "\n")
print(f"wrote {out}: {len(samples)} attempts at {len(ids)} problems")
