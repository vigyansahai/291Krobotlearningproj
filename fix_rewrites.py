"""Have the teacher (Luna) check Qwen's rewrites and patch only the wrong lines. Calls cost money.

    python fix_rewrites.py --sample rewrites/full/judgments_sample.json --dry-run   # show a request, no API call
    python fix_rewrites.py --sample rewrites/full/judgments_sample.json             # only the hand-graded rewrites
    python fix_rewrites.py                                                          # all of them

Reads rewrites/full/whole/Qwen3-1.7B/<format>.jsonl. Raw replies are appended to rewrites/full/fixed/replies.jsonl,
so a rerun only requests what is missing. rewrites/full/fixed/<format>.jsonl is rebuilt from the replies each time:
same fields, patched "solution", "fix" = ok or edited. Rows whose edits don't apply cleanly are left out.
"""
import argparse
import html
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI

from math_utils import last_boxed
from rewrite import unbox
from split_correct import FORMATS
from teacher import EFFORT, MODEL, ROOT

SOURCE = ROOT / "rewrites/full/whole/Qwen3-1.7B"
OUT = ROOT / "rewrites/full/fixed"
TAIL = "### ✅ Final Answer:"
PRICE = {"input": 0.10, "cached": 0.01, "output": 0.50}  # USD per 1M tokens, as in teacher_outputs/viewer.html


def apply_edits(solution, reply):
    """Return (patched solution, "ok" or "edited"), or (None, reason) if the reply can't be applied exactly."""
    edits = re.findall(r"<edit>\s*<old>(.*?)</old>\s*<new>(.*?)</new>\s*</edit>", reply, re.DOTALL)
    if not edits:
        return (solution, "ok") if reply.strip() == "OK" else (None, "unreadable reply")
    body, tail = solution.rsplit(TAIL, 1)
    for old, new in edits:
        old, new = html.unescape(old).strip(), html.unescape(new).strip()  # Luna sometimes writes < as &lt;
        # Match on the words, so that differences in spaces and line breaks don't matter.
        pattern = r"\s*".join(map(re.escape, old.split()))
        found = len(re.findall(pattern, body)) if pattern else 0
        # A long wrong line that appears twice is replaced both times; a short one would be a guess.
        if found == 0 or found > 1 and len(old) < 12:
            return None, f"old text found {found} times"
        body = re.sub(pattern, lambda m: new, body)
    return unbox(body) + TAIL + tail, "edited"


def cost(u):
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    return ((u["input_tokens"] - cached) * PRICE["input"] + cached * PRICE["cached"]
            + u["output_tokens"] * PRICE["output"]) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", help="only the rewrites listed in this judgments file")
    ap.add_argument("--workers", type=int, default=16, help="requests in flight at once")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = {(r["id"], f): r for f in FORMATS for r in map(json.loads, (SOURCE / f"{f}.jsonl").open())}
    wanted = list(rows)
    if args.sample:
        wanted = [(j["id"], j["format"]) for j in json.loads((ROOT / args.sample).read_text()) if j["kind"] == "rewrite"]
    replies_path = OUT / "replies.jsonl"
    replies = {(r["id"], r["format"]): r for r in map(json.loads, replies_path.open())} if replies_path.exists() else {}
    todo = [k for k in wanted if k not in replies]
    print(f"{len(wanted)} rewrites selected, {len(wanted) - len(todo)} already checked, {len(todo)} to request")
    instructions = (ROOT / "prompts" / "fix.md").read_text().strip()
    build = lambda k: f"{instructions}\n\nProblem:\n{rows[k]['question'].strip()}\n\nSolution:\n{rows[k]['solution']}"
    if args.dry_run:
        print(f"--- first request {todo[0]} ---\n{build(todo[0])}")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    if todo:
        load_dotenv(ROOT / ".env")
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set; add it to .env")
        client = OpenAI(max_retries=5, timeout=900)
        ask = lambda k: client.responses.create(model=MODEL, reasoning={"effort": EFFORT}, input=build(k))
        with replies_path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(ask, k): k for k in todo}
            for i, future in enumerate(as_completed(futures), 1):
                key = futures[future]
                try:
                    resp = future.result()
                    if resp.status != "completed":
                        raise RuntimeError(f"status={resp.status}")
                except Exception as e:  # not saved, so rerunning retries it
                    print(f"[{i}/{len(todo)}] {key} FAILED: {e}", flush=True)
                    continue
                replies[key] = {"id": key[0], "format": key[1], "response": resp.output_text,
                                "model": resp.model, "usage": resp.usage.model_dump()}
                f.write(json.dumps(replies[key]) + "\n")
                f.flush()
                if i % 100 == 0 or i == len(todo):
                    print(f"[{i}/{len(todo)}] spent so far ${sum(cost(r['usage']) for r in replies.values()):.2f}", flush=True)

    counts = {}
    for fmt in FORMATS:
        with (OUT / f"{fmt}.jsonl").open("w") as f:
            for key, reply in replies.items():
                if key[1] != fmt:
                    continue
                solution, status = apply_edits(rows[key]["solution"], reply["response"])
                counts[status] = counts.get(status, 0) + 1
                if solution:
                    assert last_boxed(solution) == last_boxed(rows[key]["solution"]), key
                    f.write(json.dumps({**rows[key], "solution": solution, "response": solution, "fix": status}) + "\n")
    print(f"{len(replies)} replies: {counts}; total cost ${sum(cost(r['usage']) for r in replies.values()):.2f}")


if __name__ == "__main__":
    main()
