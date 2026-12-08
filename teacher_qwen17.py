"""Qwen3-1.7B as the teacher: it writes the training solutions itself, in the three styles.

    python teacher_qwen17.py generate FOLDER --shard 0 --num-shards 4   # one GPU
    python teacher_qwen17.py collect FOLDER        # -> teacher_outputs/teacher17/, splits/train_teacher17.jsonl

Problems are those of splits/train_qwen17.jsonl (the run on 1.7B's plain answers), taken one subject at a time. Each
gets the student's usual prompt plus a sentence for the style (prompts/small/, cut down from the Luna prompts for a
weak teacher). collect takes, per problem and style, the first sample with the right answer that fits the training
limit (a mistake sample must contain a "Watch out" warning) and keeps problems usable in all three.
run_teacher_qwen17.sbatch runs both steps and the SFT runs. Only the final
answer is checked, not the steps.
"""
import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from math_utils import is_correct, last_boxed
from split_correct import FORMATS

ROOT = Path(__file__).parent


def read(path):
    return [json.loads(line) for line in path.open()]


def problems(limit=None):
    rows = read(ROOT / "splits" / "train_qwen17.jsonl")
    random.Random(0).shuffle(rows)
    by_subject = defaultdict(list)
    for r in rows:
        by_subject[r["subject"]].append(r)
    turns = zip_longest(*(by_subject[s] for s in sorted(by_subject)))
    return [r for turn in turns for r in turn if r][:limit]


def generate(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = problems(args.limit)[args.shard::args.num_shards]
    styles = {f: (ROOT / "prompts" / "small" / f"{f}.md").read_text().strip() for f in FORMATS}
    items = [(r, f) for r in rows for f in FORMATS]
    model = str(ROOT / "models" / "Qwen3-1.7B")
    tok = AutoTokenizer.from_pretrained(model)
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"{r['question']}\n\n{styles[f]}"}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for r, f in items]
    llm = LLM(model, dtype="half", max_model_len=8192, seed=args.shard, gpu_memory_utilization=0.85)
    params = SamplingParams(n=args.samples, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, max_tokens=3000)
    outputs = llm.generate(prompts, params)
    path = args.folder / f"samples_{args.shard}of{args.num_shards}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for (r, fmt), output in zip(items, outputs):
            for j, o in enumerate(output.outputs):
                text, cut = o.text.strip(), o.finish_reason == "length"
                correct = bool(not cut and last_boxed(text) is not None and is_correct(r["gold"], text))
                f.write(json.dumps({"id": r["id"], "format": fmt, "sample": j, "text": text, "truncated": cut,
                                    "correct": correct}) + "\n")
    print(f"wrote {path}", flush=True)


def collect(folder, keep):
    from student.encode import encode_prompt, load_tokenizer
    tok = load_tokenizer(ROOT / "models" / "Qwen3-0.6B", local_files_only=True)
    rows = problems()
    by_id = {r["id"]: r for r in rows}
    samples = [x for p in sorted(folder.glob("samples_*.jsonl")) for x in read(p)]
    good = {}
    for x in sorted(samples, key=lambda x: x["sample"]):
        key = x["id"], x["format"]
        if key in good or not x["correct"] or (x["format"] == "mistake" and "watch out" not in x["text"].lower()):
            continue
        prompt = len(encode_prompt(tok, by_id[x["id"]]["question"], add_instruction=True)["input_ids"])
        length = len(tok(x["text"]).input_ids)
        if length >= 60 and prompt + length + 5 <= 3072:  # not a bare answer, and short enough to train on
            good[key] = {**x, "tokens": length}
    complete = [r for r in rows if all((r["id"], f) in good for f in FORMATS)]
    print(f"usable in all three styles: {len(complete)} of {len({x['id'] for x in samples})} problems; "
          f"keeping {min(keep, len(complete))}")
    complete = complete[:keep]

    out = ROOT / "teacher_outputs" / "teacher17"
    out.mkdir(parents=True, exist_ok=True)
    for fmt in FORMATS:
        with (out / f"{fmt}.jsonl").open("w") as f:
            for r in complete:
                f.write(json.dumps({**{k: r[k] for k in ("id", "subject", "level", "question", "gold")}, "format": fmt,
                                    "model": "Qwen3-1.7B", "solution": good[r["id"], fmt]["text"],
                                    "correct": True}) + "\n")
        made = [x for x in samples if x["format"] == fmt]
        lengths = [good[r["id"], fmt]["tokens"] for r in complete]
        texts = [good[r["id"], fmt]["text"] for r in complete]
        warned = sum("watch out" in t.lower() for t in texts)
        rule = sum(bool(re.search(r"rule|method|theorem|formula|principle|property|identity|law", t[:500], re.I))
                   for t in texts)
        print(f"{fmt:10} samples: {sum(x['correct'] for x in made) / len(made):.0%} right, "
              f"{sum(x['truncated'] for x in made) / len(made):.0%} cut off | kept: median "
              f"{statistics.median(lengths) if lengths else 0:.0f} tokens, 'Watch out' in {warned}, "
              f"names a rule near the start in {rule}")
    ids = {r["id"] for r in complete}
    with (ROOT / "splits" / "train_teacher17.jsonl").open("w") as f:
        f.writelines(line for line in (ROOT / "splits" / "train_ready.jsonl").open() if json.loads(line)["id"] in ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "collect"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, help="only the first N problems")
    ap.add_argument("--samples", type=int, default=3, help="attempts per problem and style")
    ap.add_argument("--keep", type=int, default=500, help="collect: most problems to train on")
    args = ap.parse_args()
    collect(args.folder, args.keep) if args.stage == "collect" else generate(args)


if __name__ == "__main__":
    main()
