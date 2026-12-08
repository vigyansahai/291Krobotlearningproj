"""How faithful are rewrites to Luna's solutions? Compares the first sample of each, before any filtering.

    python check_rewrites.py results/rewrite/<jobid>/whole results/rewrite/<jobid>/pieces

math kept: share of Luna's formulas found again in the rewrite (spacing and delimiters ignored).
new numbers: rewrites containing a number that is in neither Luna's solution nor the problem (possible invention).
warnings: mistake-format warning phrases, rewrite vs Luna. bad $$: unbalanced display math. chatter: opens with
"Sure", "Here is" and the like. cut off: hit the token limit.
These are rough text checks; they cannot tell whether the reasoning is right.
"""
import json
import re
import sys
from pathlib import Path

from rewrite import dollars
from split_correct import FORMATS

CHATTER = r"(?i)\W*(sure|here|certainly|okay|ok\b|alright|let me|let's rewrite|below|rewritten)"
WARNING = r"(?i)mistake|careful|do not|don't|avoid|watch out|incorrect|not to "


def norm(text):
    text = re.sub(r"\\\\\[[^\]]*\]|\\(left|right|quad|qquad|,|!|;|:| )|\\boxed|[\s{}.,&]", "", text)
    return text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def formulas(text):
    found = re.findall(r"\$\$(.+?)\$\$|\$([^$]+?)\$", dollars(text), flags=re.S)
    return [f for f in (norm(a or b) for a, b in found) if len(f) >= 4]  # skip lone symbols like $x$


def numbers(text):
    return set(re.findall(r"\d+", re.sub(r"(?m)^#+ Step \d+", "", text)))


def main():
    luna = {f: {r["id"]: r for r in map(json.loads, open(f"teacher_outputs/{f}.jsonl"))} for f in FORMATS}
    folders = {d: [json.loads(line) for p in sorted(Path(d).glob("*_shard*.jsonl")) for line in p.open()]
               for d in sys.argv[1:]}
    shared = set.intersection(*({r["id"] for r in rows} for rows in folders.values()))
    print(f"{len(shared)} problems shared by all folders")
    print(f"{'folder':34}{'model':12}{'format':11}{'n':>4}{'math kept':>11}{'new numbers':>13}{'warnings':>11}{'bad $$':>8}{'chatter':>9}{'cut off':>9}")
    for folder, rows in folders.items():
        for model in sorted({r["model"] for r in rows}):
            for fmt in FORMATS:
                group = [r for r in rows if r["model"] == model and r["format"] == fmt and r["sample"] == 0
                         and r["id"] in shared]
                kept, new, warn, warn_luna = [], 0, 0, 0
                for r in group:
                    src, out = luna[fmt][r["id"]]["solution"], r["solution"]
                    f = formulas(src)
                    if f:
                        flat = norm(dollars(out).replace("$", ""))
                        kept.append(sum(x in flat for x in f) / len(f))
                    new += bool(numbers(out) - numbers(src) - numbers(r["question"]))
                    warn += len(re.findall(WARNING, out))
                    warn_luna += len(re.findall(WARNING, src))
                n = len(group)
                w = f"{warn / warn_luna:.0%}" if fmt == "mistake" else "-"
                print(f"{folder[-34:]:34}{model:12}{fmt:11}{n:>4}{sum(kept) / len(kept):>11.0%}{new / n:>13.0%}{w:>11}"
                      f"{sum(r['solution'].count('$$') % 2 for r in group) / n:>8.0%}"
                      f"{sum(bool(re.match(CHATTER, r['solution'])) for r in group) / n:>9.0%}"
                      f"{sum(r['truncated'] for r in group) / n:>9.0%}")


if __name__ == "__main__":
    main()
