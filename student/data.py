"""Load candidate SFT samples from the project's existing JSONL files."""

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]
# Train on another data set, e.g. the Qwen rewrites: TEACHER_DIR=rewrites/full/fixed TRAIN_SPLIT=train_rewrite
TEACHER_DIR = os.environ.get("TEACHER_DIR", "teacher_outputs")
TRAIN_SPLIT = os.environ.get("TRAIN_SPLIT", "train_ready")
_SOURCE_FILES = {
    "mathOnly": "mathOnly.jsonl",
    "principle": "principle.jsonl",
    "mistake": "mistake.jsonl",
    "human": "solutions.jsonl",
}


def _require_text(row: dict, field: str, location: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: {field!r} must be a non-empty string")
    return value


def _read_index(path: Path) -> dict[str, tuple[dict, str]]:
    index = {}
    relative_path = path.relative_to(_ROOT)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            location = f"{relative_path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            question_id = _require_text(row, "id", location)
            if question_id in index:
                first_location = index[question_id][1]
                raise ValueError(
                    f"{location}: duplicate ID {question_id!r} (first seen at {first_location})"
                )
            index[question_id] = (row, location)
    return index


def load_samples(
    strategy: str,
    split: str = TRAIN_SPLIT,
    question_ids: Sequence[str] | None = None,
) -> list[dict]:
    """Return ID and user/assistant messages, preserving the selected ID order.

    Use an existing split basename (without .jsonl). When supplied, question_ids
    must be an ordered sequence of unique IDs from that split. Malformed or
    inconsistent data raises ValueError, and file errors propagate as OSError.
    """
    if not isinstance(strategy, str) or strategy not in _SOURCE_FILES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from: {', '.join(_SOURCE_FILES)}")
    if not isinstance(split, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", split):
        raise ValueError(f"Invalid split {split!r}: use a split basename without .jsonl")

    split_path = _ROOT / "splits" / f"{split}.jsonl"
    questions = _read_index(split_path)
    if question_ids is None:
        selected = list(questions)
    else:
        if isinstance(question_ids, (str, bytes)) or not isinstance(question_ids, Sequence):
            raise ValueError("question_ids must be an ordered sequence of question IDs")
        selected = []
        seen = set()
        for question_id in question_ids:
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError(f"question_ids contains an invalid ID: {question_id!r}")
            if question_id in seen:
                raise ValueError(f"question_ids contains duplicate ID {question_id!r}")
            if question_id not in questions:
                raise ValueError(f"splits/{split}.jsonl: ID {question_id!r} is missing")
            seen.add(question_id)
            selected.append(question_id)

    source_path = _ROOT / ("teacher_outputs" if strategy == "human" else TEACHER_DIR) / _SOURCE_FILES[strategy]
    answers = _read_index(source_path)
    solution_field = "official_solution" if strategy == "human" else "solution"
    samples = []
    for question_id in selected:
        question_row, question_location = questions[question_id]
        question_context = f"{question_location} (ID {question_id!r})"
        question = _require_text(question_row, "question", question_context)
        if question_id not in answers:
            raise ValueError(f"{source_path.relative_to(_ROOT)}: missing solution for ID {question_id!r}")
        answer_row, answer_location = answers[question_id]
        context = f"{answer_location} (ID {question_id!r})"
        solution = _require_text(answer_row, solution_field, context)
        if strategy != "human":
            if answer_row.get("correct") is not True:
                raise ValueError(f"{context}: teacher record must have correct=true")
            if answer_row.get("format") != strategy:
                raise ValueError(f"{context}: expected format {strategy!r}")
            for field in ("question", "subject", "level", "gold"):
                expected = _require_text(question_row, field, question_context)
                if answer_row.get(field) != expected:
                    raise ValueError(f"{context}: {field!r} does not match {question_location}")

        samples.append({
            "id": question_id,
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": solution},
            ],
        })
    return samples
