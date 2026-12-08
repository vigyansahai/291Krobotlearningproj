"""Does training on Qwen's rewrites beat training on Luna's own text? Same problems, order and settings for both.

    python sft_compare.py base                       # untrained student, measured with two seeds (noise)
    python sft_compare.py luna principle             # train on teacher_outputs/principle.jsonl
    python sft_compare.py rewrite principle          # train on rewrites/full/fixed/principle.jsonl
    python sft_compare.py qwen17                     # train on 1.7B's own correct answers (make_qwen17_data.py)
    python sft_compare.py qwen32 principle           # train on Qwen3-32B as teacher (teacher_qwen32.py)
    python sft_compare.py teacher17 principle        # train on 1.7B writing in each style (teacher_qwen17.py)
    python sft_compare.py report                     # table of everything finished so far

One pass over the 985 problems of splits/train_rewrite.jsonl (settings: student/controller-v100.json), scored on all
360 reward problems (4 samples) after 100, 250, 500 and 985 updates (qwen32 uses splits/train_qwen32.jsonl, and its
last step is that file's size if smaller). Results go to results/sft/. Run with
run_sft.sbatch. STUDENT=Qwen3-1.7B (in front of sbatch or report) uses 1.7B as the student: results/sft-Qwen3-1.7B/.
"""
import json
import os
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).parent
STUDENT = os.environ.get("STUDENT", "Qwen3-0.6B")
OUT = ROOT / "results" / ("sft" if STUDENT == "Qwen3-0.6B" else f"sft-{STUDENT}")
REVISIONS = {"Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"}  # HANDOFF.md
FORMATS = ["mathOnly", "principle", "mistake"]
CHECKPOINTS = [100, 250, 500, 985]
SEED = 42

read = lambda path: [json.loads(line) for line in path.open()]
checkpoints = lambda n: [c for c in CHECKPOINTS if c < n] + [n]  # n = number of training problems


def report():
    results = {p.parent.relative_to(OUT).parts: json.loads(p.read_text()) for p in OUT.glob("*/*/evaluation.json")}
    base = [r["accuracy"] for key, r in results.items() if key[0] == "base"]
    if base:
        print("untrained: " + ", ".join(f"{a:.1%}" for a in base) + " (two sampling seeds)")
    print(f"\n{'data':8}{'format':11}" + "".join(f"{f'@{c}':>8}" for c in CHECKPOINTS))
    for fmt in FORMATS:
        for data in ["luna", "rewrite"]:
            row = [results.get((f"{data}-{fmt}", f"eval-{c}")) for c in CHECKPOINTS]
            print(f"{data:8}{fmt:11}" + "".join(f"{r['accuracy']:8.1%}" if r else f"{'-':>8}" for r in row))
    row = [results.get(("qwen17", f"eval-{c}")) for c in CHECKPOINTS]
    print(f"{'qwen17':19}" + "".join(f"{r['accuracy']:8.1%}" if r else f"{'-':>8}" for r in row))
    for data, fmt in [(d, f) for d in ["qwen32", "teacher17"] for f in FORMATS]:
        # these have fewer problems, so the last column is their own last step
        done = {int(step[5:]): r for (name, step), r in results.items() if name == f"{data}-{fmt}"}
        last = max(done, default=0)
        row = [done.get(c) for c in CHECKPOINTS[:3]] + [done[last] if last > CHECKPOINTS[2] else None]
        note = f"  (last = @{last})" if last > CHECKPOINTS[2] else ""
        if last and last < CHECKPOINTS[2] and last not in CHECKPOINTS:
            note = f"  (last = @{last}: {done[last]['accuracy']:.1%})"
        print(f"{data + ' ' + fmt:19}" + "".join(f"{r['accuracy']:8.1%}" if r else f"{'-':>8}" for r in row) + note)


def main():
    data = sys.argv[1]
    if data == "report":
        return report()
    import student.data
    from student.checkpoint_eval import cuda_profile
    from student.controller_backend import StudentBackend, local_base
    from student.model import BaseModelConfig, LoRAConfig
    from student.rounds import Budget
    from student.vllm_eval import VLLMEvaluator

    config = json.loads((ROOT / "student" / "controller-v100.json").read_text())
    model_dir = (ROOT / "student" / config["model_dir"]).resolve()
    fmt = data if data in ("base", "qwen17") else sys.argv[2]
    run = OUT / (data if data in ("base", "qwen17") else f"{data}-{fmt}")
    split = f"train_{data}" if data in ("qwen17", "qwen32", "teacher17") else "train_rewrite"
    if data in ("qwen32", "teacher17"):
        student.data._SOURCE_FILES.update({f: f"{data}/{f}.jsonl" for f in FORMATS})
    if data == "qwen17":
        student.data._SOURCE_FILES["qwen17"] = "../rewrites/qwen17_correct.jsonl"
    if data == "rewrite":  # point the project's data loader at the rewrites instead of teacher_outputs/
        student.data._SOURCE_FILES.update({f: f"../rewrites/full/fixed/{f}.jsonl" for f in FORMATS})
    if STUDENT == "Qwen3-0.6B":
        base, runtime = local_base(model_dir, config["dtype"], config["device"])
    else:  # the project's loader only accepts the pinned 0.6B weights; both sizes have identical tokenizer files
        model_dir = ROOT / "models" / STUDENT
        runtime = cuda_profile(config["device"], config["dtype"])[1]
        base = BaseModelConfig(model_id=f"Qwen/{STUDENT}", revision=REVISIONS[STUDENT], local_dir=model_dir,
                               dtype=config["dtype"], device=config["device"], local_files_only=True)
    base = replace(base, gradient_checkpointing=config["gradient_checkpointing"])
    lora = LoRAConfig(**config["lora"])
    backend = StudentBackend.start(base, lora, run / "training", runtime, seed=config["seed"],
                                   optimizer_options=config["optimizer"])
    vllm = VLLMEvaluator(model_dir, config["dtype"], lora.rank, config["eval_samples"], config["vllm_gpu_memory"],
                         merge=True)
    reward_ids = [r["id"] for r in read(ROOT / "splits" / "reward.jsonl")]

    def evaluate(name, seed=SEED, base_only=False):
        result = vllm.evaluate(backend.student, reward_ids, run / name, seed=seed, base_only=base_only)
        print(f"RESULT {run.name} {name}: accuracy {result['accuracy']:.2%} "
              f"({result['generation_seconds']:.0f} s)", flush=True)

    if data == "base":
        evaluate("seed-42", base_only=True)
        evaluate("seed-43", seed=43, base_only=True)
        return
    ids = [r["id"] for r in read(ROOT / "splits" / f"{split}.jsonl")]
    random.Random(0).shuffle(ids)
    done = 0
    for number, checkpoint in enumerate(checkpoints(len(ids))):
        chunk = ids[done:checkpoint]
        outcome = backend.train(str(number), [(i, fmt) for i in chunk], budget=Budget(questions=len(chunk)),
                                micro_batch_size=config["micro_batch_size"], accumulation=config["accumulation"],
                                add_instruction=config["training_prompt"] == "B", max_length=config["max_length"])
        done = checkpoint
        print(f"RESULT {run.name} trained {done}: loss {outcome.metrics['round']['mean_loss']:.3f}", flush=True)
        evaluate(f"eval-{checkpoint}")


if __name__ == "__main__":
    main()
