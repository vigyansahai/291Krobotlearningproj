"""Fast Reward evaluation with vLLM: one engine for the whole run, each round's adapter loaded with a LoRARequest.

Turn it on with "eval_backend": "vllm" in the Student config. Optional keys:
  "eval_samples"     answers per question (default 4); accuracy is the share of all answers that are correct
  "vllm_gpu_memory"  share of GPU memory vLLM may take (default 0.35; training uses the same GPU)
  "vllm_merge"       true: instead of a LoRA request, copy base + adapter weights into a plain engine before each
                     evaluation. About 3x faster on V100; relies on vLLM 0.10.2 V0 internals (VLLM_USE_V1=0)
Prompt and sampling match student/evaluate.py: same chat template and instruction, thinking off, temperature 0.7,
top_p 0.8, top_k 20, up to 4096 new tokens. Grading is math_utils.is_correct.
"""
import json
import re
import time
from pathlib import Path

from student.checkpoint_eval import ROOT
from student.encode import encode_prompt, load_tokenizer
from student.evaluate import GENERATION
from student.model import save_adapter

MAX_LORA_RANKS = (8, 16, 32, 64, 128, 256)  # values vLLM accepts for max_lora_rank


def sampling_options(samples):
    return {"n": samples, "temperature": GENERATION["temperature"], "top_p": GENERATION["top_p"],
            "top_k": GENERATION["top_k"], "min_p": 0.0, "max_tokens": GENERATION["max_new_tokens"]}


def engine_options(dtype, lora_rank, gpu_memory):
    options = dict(dtype=dtype, seed=0, max_model_len=6144, gpu_memory_utilization=gpu_memory,
                   enable_lora=lora_rank is not None)
    if lora_rank is not None:
        options.update(max_loras=1, max_lora_rank=next(r for r in MAX_LORA_RANKS if r >= lora_rank))
    return options


def load_engine(model_dir, options):
    from vllm import LLM

    return LLM(str(model_dir), **options)


def adapter_request(path, number):
    from vllm.lora.request import LoRARequest

    return LoRARequest(f"adapter-{number}", number, str(path.resolve()))


def merged_weights(student, base_only=False):
    """(name, tensor) for every LoRA target: base + adapter, or the untouched base weight."""
    from peft.tuners.lora import LoraLayer

    for name, module in student.model.named_modules():
        if isinstance(module, LoraLayer):
            base = module.get_base_layer().weight.detach()
            weight = base.float()
            if not base_only:
                weight = weight + module.get_delta_weight("default").float()
            yield name.removeprefix("base_model.model.") + ".weight", weight.to(base.dtype).cpu()


def load_into_engine(engine, weights):
    """Overwrite the running engine's weights in place."""
    weights = list(weights)
    model = engine.llm_engine.model_executor.driver_worker.model_runner.model
    loaded = model.load_weights(iter(weights))
    # vLLM fuses q/k/v and gate/up into one tensor each; a name it doesn't know would be skipped silently.
    expected = {re.sub(r"\.(gate|up)_proj\.", ".gate_up_proj.", re.sub(r"\.[qkv]_proj\.", ".qkv_proj.", name))
                for name, _ in weights}
    if not weights or not expected <= set(loaded):
        raise RuntimeError(f"vLLM did not take the merged weights: {sorted(expected - set(loaded))[:3]}")
    engine.reset_prefix_cache()


def generate_records(engine, tokenizer, rows, *, samples, seed, lora=None, strict=False):
    """Run the project's shared vLLM decoding and Math-Verify grading."""
    from math_utils import is_correct, last_boxed
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    prompts = [encode_prompt(tokenizer, row["question"], add_instruction=True)["input_ids"] for row in rows]
    options = sampling_options(samples)
    if isinstance(seed, int):
        params = SamplingParams(**options, seed=seed)
    else:
        params = [SamplingParams(**options, seed=value) for value in seed]
    start = time.time()
    outputs = engine.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts],
                              params, lora_request=lora, use_tqdm=False)
    seconds = time.time() - start
    records = []
    for row, out, ids in zip(rows, outputs, prompts, strict=strict):
        completions = out.outputs
        if strict:
            completions = sorted(completions, key=lambda c: c.index)
            if (not out.finished or list(out.prompt_token_ids) != ids
                    or [c.index for c in completions] != list(range(samples))):
                raise ValueError(f"Unexpected vLLM completions for {row['id']}")
        records.extend(
            {"id": row["id"], "sample": k, "gold": row["gold"], "answer": last_boxed(c.text),
             "correct": is_correct(row["gold"], c.text), "generated_tokens": len(c.token_ids),
             "truncated": c.finish_reason == "length", "response": c.text}
            for k, c in enumerate(completions)
        )
    return records, seconds


class VLLMEvaluator:
    merge = False

    def __init__(self, model_dir, dtype, lora_rank, samples=4, gpu_memory=0.35, merge=False):
        self.samples = samples
        self.merge = merge
        self.tokenizer = load_tokenizer(model_dir, local_files_only=True)
        self.rows = {r["id"]: r for r in map(json.loads, (ROOT / "splits/reward.jsonl").open())}
        self.llm = load_engine(model_dir, engine_options(dtype, None if merge else lora_rank, gpu_memory))
        self.loaded = 0  # every saved adapter gets a new LoRA id, so vLLM never reuses stale weights

    def evaluate(self, student, ids, output, *, seed, base_only=False):
        """Grade the reward questions `ids` on the live adapter (or the bare base model) and write
        output/answers.jsonl and output/evaluation.json. A finished evaluation is reused on resume."""
        output = Path(output)
        summary = output / "evaluation.json"
        if summary.is_file():
            return json.loads(summary.read_text())
        output.mkdir(parents=True, exist_ok=True)
        lora = None
        if not base_only:
            adapter = output / "adapter"
            if not adapter.exists():
                save_adapter(student, adapter)
            if not self.merge:
                self.loaded += 1
                lora = adapter_request(adapter, self.loaded)
        if self.merge:  # also for base_only, to undo the previous round's adapter
            load_into_engine(self.llm, merged_weights(student, base_only))

        rows = [self.rows[i] for i in ids]
        records, seconds = generate_records(self.llm, self.tokenizer, rows, samples=self.samples, seed=seed, lora=lora)
        with (output / "answers.jsonl").open("w") as f:
            f.writelines(json.dumps(record) + "\n" for record in records)
        tokens = sum(r["generated_tokens"] for r in records)
        result = {"status": "completed", "backend": "vllm", "base_only": base_only, "questions": len(rows),
                  "samples": self.samples, "completed": len(rows), "planned": len(rows), "answers": len(records),
                  "correct": sum(r["correct"] for r in records),
                  "accuracy": sum(r["correct"] for r in records) / len(records),
                  "truncated": sum(r["truncated"] for r in records), "generated_tokens": tokens,
                  "generation_seconds": seconds, "tokens_per_second": tokens / seconds if seconds else None}
        summary.write_text(json.dumps(result, indent=1))
        return result
