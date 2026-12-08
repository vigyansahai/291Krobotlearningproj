"""Qwen3-32B (OpenRouter, DeepInfra) as the teacher, with the same three teaching prompts as Luna. Costs money.

    python teacher_qwen32.py --dry-run     # show the order and one request, no API call
    python teacher_qwen32.py --limit 1     # one problem x 3 prompts
    python teacher_qwen32.py               # until 985 problems are usable in all three, or money runs out
    python teacher_qwen32.py --rebuild     # rebuild the files from the saved replies, no API calls

Problems: those of splits/train_rewrite.jsonl first (the other SFT runs used them), then the rest of train_ready,
rotating over subjects. Each problem gets all three prompts before moving on, so stopping at any point leaves formats
and subjects balanced (a problem is dropped at its first unusable reply). Prompts are the committed ones (HEAD), which produced the Luna data, plus NOTES below. Thinking is off.
A reply that skips the <solution> tags is used whole. Needs OPENROUTER_API_KEY in .env. Replies are appended to teacher_outputs/qwen32/replies.jsonl, so a rerun only
requests what is missing. From them it rebuilds teacher_outputs/qwen32/<format>.jsonl (right final answer, short
enough to train on; the steps are not checked) and splits/train_qwen32.jsonl (usable in all three formats).
"""
import argparse
import json
import os
import random
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import zip_longest
from pathlib import Path

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

from math_utils import is_correct, last_boxed
from split_correct import FORMATS, usable
from student.encode import encode_prompt, load_tokenizer

ROOT = Path(__file__).parent
OUT = ROOT / "teacher_outputs" / "qwen32"
MODEL = "qwen/qwen3-32b"
PROVIDER = {"only": ["deepinfra"], "sort": "price"}
# Added to Luna's prompts: without it Qwen wrote the lesson outside the tags and a bare solution inside them.
ONLY_TAGS = "The reader sees only the text between the tags, so write the complete {} there, not a shortened solution."
NOTES = {"principle": ONLY_TAGS.format("principle-first explanation, starting with the general intuition,"),
         "mistake": ONLY_TAGS.format("step by step solution with each common-mistake warning at its step")}


# e.g. "### Final Rigorous Proof"
HEADING = re.compile(r"^(?:#+|\*\*)[^\n]*(?:rigorous|formal|final)[^\n]*(?:proof|solution)[^\n]*$", re.I | re.M)


def read(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def order():
    """train_ready rows: the train_rewrite problems first, each group taken one subject at a time."""
    first = {r["id"] for r in read(ROOT / "splits" / "train_rewrite.jsonl")}
    ready = read(ROOT / "splits" / "train_ready.jsonl")
    random.Random(0).shuffle(ready)
    rows = []
    for group in ([r for r in ready if r["id"] in first], [r for r in ready if r["id"] not in first]):
        by_subject = defaultdict(list)
        for r in group:
            by_subject[r["subject"]].append(r)
        turns = zip_longest(*(by_subject[s] for s in sorted(by_subject)))
        rows += [r for turn in turns for r in turn if r]
    return rows


def parse(row, fmt, reply, tok):
    """The training row for one reply, or None if it is cut off, wrong or too long."""
    if reply["finish_reason"] == "length":
        return None
    text = reply["response"]
    # The last tagged block. A finished reply without the tags (or just one of them) is the write-up itself.
    found = re.findall(r"<solution>(.*?)</solution>", text, re.DOTALL)
    solution = (found[-1] if found else text.split("<solution>")[-1].replace("</solution>", "")).strip()
    if found and len(tok(solution).input_ids) < 100:
        # Only the answer is inside the tags: take the write-up above them (from its heading, if it has one).
        before = text[:text.rfind("<solution>")]
        headings = list(HEADING.finditer(before))
        write_up = re.sub(r"(\n[ \t]*(#+|-{3,})?[ \t]*)+$", "", before[headings[-1].start() if headings else 0:].rstrip())
        write_up = write_up.strip()
        has_answer = last_boxed(write_up) and is_correct(row["gold"], write_up)
        solution = write_up if has_answer else f"{write_up}\n\n{solution}"
    if not last_boxed(solution):
        return None
    check = {"solution": solution, "gold": row["gold"], "correct": is_correct(row["gold"], solution)}
    prompt = len(encode_prompt(tok, row["question"], add_instruction=True)["input_ids"])
    if not usable(check) or prompt + len(tok(solution).input_ids) + 5 > 3072:
        return None
    return {**{k: row[k] for k in ("id", "subject", "level", "question", "gold")},
            "format": fmt, "model": MODEL, "solution": solution, "correct": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=985, help="stop at this many problems usable in all three")
    ap.add_argument("--limit", type=int, help="only the first N problems")
    ap.add_argument("--max-usd", type=float, default=5.0, help="stop requesting once this much has been spent")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="only rebuild the files from the saved replies, no API calls")
    args = ap.parse_args()

    committed = lambda f: subprocess.check_output(["git", "show", f"HEAD:prompts/{f}.md"], text=True, cwd=ROOT)
    prompts = {f: f"{committed(f).strip()}\n{NOTES.get(f, '')}".strip() for f in FORMATS}
    build = lambda r, f: f"{prompts[f]}\n\nProblem:\n{r['question'].strip()}"
    rows = order()[:args.limit]
    if args.dry_run:
        print(f"{len(rows)} problems; first six: {[r['id'] for r in rows[:6]]}")
        print(f"--- first request ---\n{build(rows[0], FORMATS[0])}")
        return

    load_dotenv(ROOT / ".env")
    if args.rebuild:
        os.environ["OPENROUTER_API_KEY"] = "unused"
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set; add it to .env")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                    max_retries=6, timeout=600)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(ROOT / "models" / "Qwen3-0.6B", local_files_only=True)
    replies = {(r["id"], r["format"]): r for r in read(OUT / "replies.jsonl")}
    spent = lambda: sum(r["usage"].get("cost") or 0 for r in replies.values())

    def ask(row, fmt):
        return client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": build(row, fmt)}],
            temperature=0.7, top_p=0.8, max_tokens=4096,
            extra_body={"provider": PROVIDER, "service_tier": "flex",  # 20% cheaper than standard
                        "reasoning": {"enabled": False}, "usage": {"include": True}})

    good, complete = {}, set()

    def add(row, fmt):
        parsed = parse(row, fmt, replies[row["id"], fmt], tok)
        if parsed:
            good[row["id"], fmt] = parsed
            if all((row["id"], f) in good for f in FORMATS):
                complete.add(row["id"])

    for r in rows:
        for fmt in FORMATS:
            if (r["id"], fmt) in replies:
                add(r, fmt)

    def next_format(i):
        """The prompt to request next for problem i: None once all three are in or any reply is unusable."""
        keys = [(rows[i]["id"], f) for f in FORMATS[i % 3:] + FORMATS[:i % 3]]  # which goes first rotates
        if any(k in replies and k not in good for k in keys):
            return None
        return next((k[1] for k in keys if k not in replies), None)

    # A problem's three prompts are sent one after another and it is dropped at the first unusable reply, so money
    # only goes into problems that can end up usable in all three. Problems are taken in order.
    queue = [] if args.rebuild else [i for i in range(len(rows)) if next_format(i)][::-1]
    total, limit, failed_in_a_row, got, why = spent(), args.workers, 0, 0, None
    with (OUT / "replies.jsonl").open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        running = {}
        while True:
            if not why:
                why = ("target reached" if len(complete) >= args.target else
                       "--max-usd reached" if total >= args.max_usd else
                       "too many failures in a row" if failed_in_a_row >= 100 else None)
            while queue and not why and len(running) < limit:
                i = queue.pop()
                running[pool.submit(ask, rows[i], next_format(i))] = (i, next_format(i))
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                i, fmt = running.pop(future)
                row = rows[i]
                try:
                    resp = future.result()
                    choice = resp.choices[0]
                    text = choice.message.content or ""
                    if not text:
                        raise RuntimeError(f"empty reply, finish_reason={choice.finish_reason}")
                except Exception as e:  # not saved, so it is requested again
                    status = e.status_code if isinstance(e, APIStatusError) else None
                    print(f"{row['id']} {fmt} FAILED: {type(e).__name__} {status} {str(e)[:200]}", flush=True)
                    if status == 402 and "in-flight" in str(e) and failed_in_a_row < 10:
                        limit = max(1, len(running) // 2)  # the credit left cannot cover this many at once
                        time.sleep(3)
                    elif status in (401, 402, 403):
                        why = "a key/credit error"
                    failed_in_a_row += 1
                    queue.append(i)
                    continue
                reply = {"id": row["id"], "format": fmt, "response": text, "finish_reason": choice.finish_reason,
                         "model": resp.model, "provider": getattr(resp, "provider", None),
                         "usage": resp.usage.model_dump()}
                replies[row["id"], fmt] = reply
                f.write(json.dumps(reply) + "\n")
                f.flush()
                add(row, fmt)
                if next_format(i):
                    queue.append(i)  # finish this problem before starting new ones
                total += reply["usage"].get("cost") or 0
                failed_in_a_row = 0
                got += 1
                if got % 100 == 0:
                    print(f"{len(replies)} replies, {len(complete)} problems usable in all three, ${total:.3f} spent",
                          flush=True)

    ids = [r["id"] for r in rows if r["id"] in complete]
    for fmt in FORMATS:
        lines = [json.dumps(good[r["id"], fmt]) + "\n" for r in rows if (r["id"], fmt) in good]
        (OUT / f"{fmt}.jsonl").write_text("".join(lines))
    complete = ids
    keep = set(complete[:args.target])
    with (ROOT / "splits" / "train_qwen32.jsonl").open("w") as f:
        f.writelines(line for line in (ROOT / "splits" / "train_ready.jsonl").open() if json.loads(line)["id"] in keep)
    count = {f: len(read(OUT / f"{f}.jsonl")) for f in FORMATS}
    print(f"DONE: {len(keep)} problems in splits/train_qwen32.jsonl; usable per format {count}; ${spent():.3f} spent; "
          f"stopped because: {why or 'no problems left'}")


if __name__ == "__main__":
    main()
