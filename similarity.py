"""How familiar is each set of solutions to base Qwen3-0.6B? Lower loss = closer to how it already writes.

    python similarity.py teacher_outputs teacher_outputs/test1 teacher_outputs/test2

Compares the <format>.jsonl files of the given folders on the problems they all share among the first --n that
teacher.py picks. Runs on the CPU (a few minutes per 100 solutions). For reference, on 30 problems: 0.6B's own
correct answers score 0.16, 1.7B's 0.21, official MATH solutions 1.24. This measures style distance only, not
whether training on the text helps.
"""
import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

INSTRUCTION = "Solve the problem step by step. Put your final answer in \\boxed{}."
FORMATS = ["mathOnly", "principle", "mistake"]

ap = argparse.ArgumentParser()
ap.add_argument("folders", nargs="+")
ap.add_argument("--n", type=int, default=3)
args = ap.parse_args()

load = lambda path: {r["id"]: r for r in map(json.loads, open(path))}
rows = [json.loads(line) for line in open("splits/train_pool.jsonl")]
random.Random(0).shuffle(rows)  # same order as teacher.py
files = {(folder, f): load(Path(folder) / f"{f}.jsonl") for folder in args.folders for f in FORMATS
         if (Path(folder) / f"{f}.jsonl").exists()}
questions = {r["id"]: r["question"] for r in rows}
ids = [r["id"] for r in rows if all(r["id"] in d and d[r["id"]]["solution"] for d in files.values())][:args.n]

tok = AutoTokenizer.from_pretrained("models/Qwen3-0.6B")
torch.set_num_threads(8)
model = AutoModelForCausalLM.from_pretrained("models/Qwen3-0.6B", dtype=torch.float32).eval()


@torch.no_grad()
def score(question, solution):
    """Mean loss and top-1 match on the solution, with the prompt used in training and evaluation."""
    head = tok.apply_chat_template([{"role": "user", "content": f"{question}\n\n{INSTRUCTION}"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    a = tok(head, add_special_tokens=False).input_ids
    b = tok(solution.strip(), add_special_tokens=False).input_ids
    x = torch.tensor([a + b])
    logits = model(x, use_cache=False).logits[0, len(a) - 1:-1]
    return (torch.nn.functional.cross_entropy(logits, x[0, len(a):]).item(),
            (logits.argmax(-1) == x[0, len(a):]).float().mean().item(), len(b))


print(f"{len(ids)} shared problems")
print(f"{'folder':26}{'format':11}{'correct':>8}{'loss':>7}{'top-1':>7}{'uses $':>8}{'### Step':>10}{'tokens':>8}")
for (folder, fmt), data in files.items():
    sols = [data[i]["solution"] for i in ids]
    loss, top1, n_tok = zip(*(score(questions[i], s) for i, s in zip(ids, sols)))
    share = lambda pattern: sum(bool(re.search(pattern, s)) for s in sols) / len(sols)
    correct = sum(data[i]["correct"] is True for i in ids)
    print(f"{folder:26}{fmt:11}{f'{correct}/{len(ids)}':>8}{sum(loss) / len(ids):>7.2f}{sum(top1) / len(ids):>7.0%}"
          f"{share(r'[$]'):>8.0%}{share('### Step'):>10.0%}{sorted(n_tok)[len(ids) // 2]:>8}", flush=True)
