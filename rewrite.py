"""Have Qwen rewrite Luna's solutions in its own words, as alternative training data.

    python rewrite.py --model models/Qwen3-0.6B --mode whole --out-dir results/rewrite/x    # generate (one GPU)
    python rewrite.py --collect results/rewrite/x --dest rewrites/v3/whole                  # keep one per problem

--mode whole gives Qwen the full solution at once. --mode pieces gives it the problem and one piece of the solution
at a time. Qwen gets no layout instructions and no forced opening. It is told not to use \\boxed; code appends
Luna's checked final answer. Generation writes every sample to --out-dir, and collecting writes the first
untruncated sample per problem to <dest>/<model>/<format>.jsonl, with the same fields as teacher_outputs/.
"correct" there means the final answer only: nothing checks Qwen's steps (see check_rewrites.py).
run_rewrite.sbatch runs both.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from math_utils import last_boxed
from split_correct import FORMATS

ROOT = Path(__file__).parent


def dollars(text):
    """Luna writes \\( \\) and \\[ \\]; Qwen writes $ and $$."""
    text = re.sub(r"\\\[\s*(.*?)\s*\\\]", lambda m: "$$\n" + m[1] + "\n$$", text, flags=re.S)
    return re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: "$" + m[1] + "$", text, flags=re.S)


def split_parts(solution, size=400):
    """Cut at step headings; otherwise group paragraphs until a part has about `size` characters."""
    parts = []
    for para in re.split(r"\n\s*\n", solution.strip()):
        heading = re.match(r"\s*(#{2,4} |\*\*Step|\d+[.)] )", para)
        if parts and not heading and len(parts[-1]) < size:
            parts[-1] += "\n\n" + para
        else:
            parts.append(para)
    if len(parts) > 1 and len(parts[-1]) < 80:  # a lone closing line
        last = parts.pop()
        parts[-1] += "\n\n" + last
    return parts


def unbox(text):
    """Replace every \\boxed{x} with x."""
    while (answer := last_boxed(text)) is not None:
        text = text.replace("\\boxed{" + answer + "}", answer)
    return text


def strip_label(part):
    """Drop Luna's own step number from the start of a piece, so it cannot clash with Qwen's numbering."""
    part = re.sub(r"^(\s*(?:#{2,4} *|\*\*)?)(?:Step *\d+ *[:.)—–-]*|\d+[.)](?=\s)) *", r"\1", part)
    return re.sub(r"^\s*(\*\*\*\*|#{2,4} *\n)", "", part).strip()


def renumber(text):
    """Number the "Step N" headings 1, 2, 3, ... across pieces."""
    count = iter(range(1, 1000))
    return re.sub(r"(?m)^(#{2,4} *|\*\*)Step *\d+", lambda m: f"{m[1]}Step {next(count)}", text)


def drop_own_answer(body):
    """Qwen often ends with its own "Final Answer" section; remove it, because code appends one."""
    heads = list(re.finditer(r"(?im)^[#*✅ ]*final answer", body))
    if heads and len(body) - heads[-1].start() < 300:  # only a short closing section, never real steps
        body = body[:heads[-1].start()]
    return body.strip().removesuffix("---").rstrip()


def collect(out_dir, dest):
    models = sorted({p.name.split("_shard")[0] for p in out_dir.glob("*_shard*.jsonl")})
    for model in models:
        samples = defaultdict(list)  # (format, id) -> rows
        for path in out_dir.glob(f"{model}_shard*.jsonl"):
            for row in map(json.loads, path.open()):
                samples[row["format"], row["id"]].append(row)
        folder = ROOT / dest / model
        folder.mkdir(parents=True, exist_ok=True)
        for fmt in FORMATS:
            groups = [sorted(v, key=lambda r: r["sample"]) for (f, _), v in samples.items() if f == fmt]
            good = [[r for r in g if not r["truncated"]] for g in groups]
            with (folder / f"{fmt}.jsonl").open("w") as f:
                for g in good:
                    if g:  # usage is zero because nothing was paid for; viewer.html expects the field
                        f.write(json.dumps({**g[0], "usage": {"input_tokens": 0, "output_tokens": 0}}) + "\n")
            print(f"{dest} {model} {fmt}: kept {sum(map(bool, good))}/{len(groups)} problems "
                  f"(the rest were cut off in every sample)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--mode", choices=["whole", "pieces"], default="whole")
    ap.add_argument("--out-dir")
    ap.add_argument("--collect", help="folder of generated samples to collect")
    ap.add_argument("--dest", default="rewrites/v3/whole", help="where collected rewrites go")
    ap.add_argument("--source", default="teacher_outputs", help="folder with Luna's <format>.jsonl files")
    ap.add_argument("--n", type=int, default=100, help="problems (the first N that teacher.py picks)")
    ap.add_argument("--balanced", action="store_true", help="take the N problems one subject at a time")
    ap.add_argument("--samples", type=int, default=2, help="rewrites per solution")
    ap.add_argument("--temperature", type=float, default=0.3, help="low, because we want faithful rewrites")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.collect:
        return collect(Path(args.collect), args.dest)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pool = [json.loads(line) for line in (ROOT / "splits" / "train_pool.jsonl").open()]
    random.Random(0).shuffle(pool)  # same order as teacher.py
    luna = {f: {r["id"]: r for r in map(json.loads, (ROOT / args.source / f"{f}.jsonl").open()) if r["correct"]}
            for f in FORMATS}
    ready = [r for r in pool if all(r["id"] in luna[f] for f in FORMATS)]
    if args.balanced:  # round robin over subjects; a subject that runs out is skipped
        by_subject = defaultdict(list)
        for r in ready:
            by_subject[r["subject"]].append(r)
        rounds = zip_longest(*(by_subject[s] for s in sorted(by_subject)))
        ready = [r for group in rounds for r in group if r]
    ids = [r["id"] for r in ready[:args.n]]
    items = [(luna[f][i], j) for i in ids for f in FORMATS for j in range(args.samples)][args.shard::args.num_shards]
    prompt_file = lambda name: (ROOT / "prompts" / f"{name}.md").read_text().strip()

    tok = AutoTokenizer.from_pretrained(args.model)

    def chat(content):
        return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    llm = LLM(args.model, dtype="half", max_model_len=8192, seed=0, gpu_memory_utilization=0.8)

    def generate(prompts, max_tokens):  # max_tokens: one limit per prompt
        params = [SamplingParams(temperature=args.temperature, top_p=0.8, top_k=20, min_p=0.0, max_tokens=m)
                  for m in max_tokens]
        return [o.outputs[0] for o in llm.generate(prompts, params)]

    sources = [unbox(dollars(r["solution"])) for r, _ in items]
    if args.mode == "whole":
        instructions = prompt_file("rewrite")
        prompts = [chat(f"{instructions}\n\nProblem:\n{r['question']}\n\nSolution:\n{src}")
                   for (r, _), src in zip(items, sources)]
        # Training allows 3,072 tokens for prompt + solution, so longer rewrites would be unusable anyway.
        outs = generate(prompts, [2500] * len(prompts))
        bodies = [o.text for o in outs]
        truncated = [o.finish_reason == "length" for o in outs]
    else:
        instructions = prompt_file("rewrite_piece")
        parts = [[strip_label(p) for p in split_parts(src)] for src in sources]
        written = [[] for _ in items]
        truncated = [False] * len(items)
        for k in range(max(map(len, parts), default=0)):  # one batch per piece number
            live = [i for i, p in enumerate(parts) if k < len(p)]
            prompts = [chat(f"{instructions}\n\nProblem:\n{items[i][0]['question']}\n\n"
                            f"Piece to rewrite:\n{parts[i][k]}") for i in live]
            limits = [2 * len(tok(parts[i][k]).input_ids) + 150 for i in live]  # stops a reply that runs away
            for i, o in zip(live, generate(prompts, limits)):
                written[i].append(o.text.strip().removesuffix("---").rstrip())
                truncated[i] |= o.finish_reason == "length"
            print(f"piece {k + 1}: {len(live)} solutions", flush=True)
        bodies = [renumber("\n\n".join(w)) for w in written]
    # The final answer is Luna's, which was checked against the answer key; only the steps are Qwen's.
    replies = [drop_own_answer(unbox(body))
               + f"\n\n---\n\n### ✅ Final Answer:\n\n$$\n\\boxed{{{last_boxed(r['solution'])}}}\n$$"
               for (r, _), body in zip(items, bodies)]

    name = Path(args.model).name
    out_path = Path(args.out_dir) / f"{name}_shard{args.shard}of{args.num_shards}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for (r, j), reply, cut in zip(items, replies, truncated):
            row = {k: r[k] for k in ("id", "subject", "level", "question", "gold", "format")}
            row.update(sample=j, model=name, response=reply, solution=reply.strip(),
                       correct=True, truncated=cut)
            f.write(json.dumps(row) + "\n")
    print(f"{name} shard {args.shard}: wrote {len(items)} rewrites to {out_path}", flush=True)


if __name__ == "__main__":
    main()
