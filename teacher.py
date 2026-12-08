"""Ask the teacher (GPT-6 Luna, high reasoning) to write training material for train_pool problems.

Each request is prompts/<format>.md followed by one problem. Needs OPENAI_API_KEY in .env. Calls cost money.

    python teacher.py --prompt principle --n 5 --dry-run   # show what would be sent, no API call
    python teacher.py --prompt principle --n 5

The same --seed (and --subject) picks the same problems for every format, and a larger --n only adds to them.
Results are appended to <out-dir>/<format>.jsonl (default teacher_outputs); problems already there are skipped.
"""
import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from math_utils import is_correct, last_boxed

MODEL = "gpt-6-luna"
EFFORT = "high"
ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, choices=["mathOnly", "principle", "mistake"])
    ap.add_argument("--n", type=int, default=1, help="number of problems")
    ap.add_argument("--subject", help="only this subject, e.g. intermediate_algebra")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="requests in flight at once")
    ap.add_argument("--out-dir", default="teacher_outputs", help="use another folder to try out prompt changes")
    ap.add_argument("--layout", action="store_true", help="also send prompts/layout.md (the student's own layout)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    instructions = (ROOT / "prompts" / f"{args.prompt}.md").read_text().strip()
    if not instructions:
        raise SystemExit(f"prompts/{args.prompt}.md is empty; write the prompt first.")
    if args.layout:
        instructions += "\n\n" + (ROOT / "prompts" / "layout.md").read_text().strip()
        instructions += "\nThe <solution> and </solution> tags still go around this whole layout."
    rows = [json.loads(line) for line in (ROOT / "splits" / "train_pool.jsonl").open()]
    rows = [r for r in rows if not args.subject or r["subject"] == args.subject]
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.n]

    out_path = ROOT / args.out_dir / f"{args.prompt}.jsonl"
    done = {json.loads(line)["id"] for line in out_path.open()} if out_path.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} problems selected, {len(rows) - len(todo)} already done, {len(todo)} to request")
    if not todo:
        return
    build = lambda r: f"{instructions}\n\nProblem:\n{r['question'].strip()}"
    if args.dry_run:
        print(f"--- first request ({todo[0]['id']}) ---\n{build(todo[0])}")
        return

    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set; add it to .env")
    client = OpenAI(max_retries=5, timeout=900)

    def ask(r):
        return client.responses.create(model=MODEL, reasoning={"effort": EFFORT}, input=build(r))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ask, r): r for r in todo}
        for i, future in enumerate(as_completed(futures), 1):
            r = futures[future]
            try:
                resp = future.result()
            except Exception as e:  # not saved, so rerunning retries it
                print(f"[{i}/{len(todo)}] {r['id']} FAILED: {e}", flush=True)
                continue
            if resp.status != "completed":
                print(f"[{i}/{len(todo)}] {r['id']} not saved, status={resp.status}", flush=True)
                continue
            text = resp.output_text
            # The training material is what is inside the tags. Both are None if the model did not follow the format.
            match = re.search(r"<solution>(.*)</solution>", text, re.DOTALL)
            solution = match.group(1).strip() if match else None
            correct = is_correct(r["gold"], solution) if solution and last_boxed(solution) else None
            f.write(json.dumps({"id": r["id"], "subject": r["subject"], "level": r["level"],
                                "question": r["question"], "gold": r["gold"], "format": args.prompt,
                                "model": resp.model, "effort": EFFORT, "request": build(r),
                                "response": text, "solution": solution, "correct": correct, "usage": resp.usage.model_dump()}) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] {r['id']} saved, correct={correct}, "
                  f"output tokens={resp.usage.output_tokens}", flush=True)


if __name__ == "__main__":
    main()
