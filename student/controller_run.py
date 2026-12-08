"""Connect the upstream controller loop to a durable Student training history."""

import json
from dataclasses import replace
from pathlib import Path

from student.checkpoint_eval import ROOT, Stop, frozen_json, sha256
from student.controller_backend import StudentBackend, local_base
from student.model import LoRAConfig
from student.rounds import Budget, CheckpointPolicy, _metrics


class ControllerRun:
    def __init__(self, config_path, output, controller_config, log):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_dir = (config_path.parent / config["model_dir"]).resolve()
        lora = LoRAConfig(**config["lora"])
        optimizer = config["optimizer"]
        if lora.adapter_dtype != "float32" or config["dtype"] not in ("float16", "bfloat16"):
            raise ValueError("Use FP32 LoRA with a float16 or bfloat16 base")
        self.output = output
        self.stop = Stop(float("inf"))
        self.reward_seed = config["reward_seed"]
        self.reward_batch_size = config["reward_batch_size"]
        self.reward_limit = config.get("reward_limit")
        self.training = {
            "budget": Budget(**config["round_budget"]),
            "total_budget": Budget(**config.get("total_budget", {})),
            "checkpoints": CheckpointPolicy(steps=tuple(config.get("checkpoint_steps", ()))),
            "micro_batch_size": config["micro_batch_size"], "accumulation": config["accumulation"],
            "add_instruction": config["training_prompt"] == "B",
            "max_length": config["max_length"], "stop_requested": self.stop,
        }
        positive = (self.reward_batch_size, self.training["micro_batch_size"], self.training["accumulation"],
                    config["max_length"])
        if self.reward_limit is not None:
            positive += (self.reward_limit,)
        if (any(type(value) is not int or value < 1 for value in positive)
                or config["training_prompt"] not in ("A", "B")
                or type(self.reward_seed) is not int or not 0 <= self.reward_seed < 2**63 - 10000):
            raise ValueError("Invalid Student batch, length, seed or prompt settings")
        from student.data import TEACHER_DIR, TRAIN_SPLIT
        paths = (f"splits/{TRAIN_SPLIT}.jsonl", "splits/reward.jsonl", f"{TEACHER_DIR}/mathOnly.jsonl",
                 f"{TEACHER_DIR}/principle.jsonl", f"{TEACHER_DIR}/mistake.jsonl", "teacher_outputs/solutions.jsonl",
                 "student/templates/qwen3_training.jinja")
        manifest = output / "student-config.json"
        if log and (not manifest.exists() or any("student" not in row for row in log)):
            raise ValueError("Choose a new run name for the real Student")
        frozen_json(manifest, {"student": config, "controller": controller_config,
                               "inputs_sha256": {name: sha256(ROOT / name) for name in paths}})

        base, runtime = local_base(model_dir, config["dtype"], config["device"])
        # Recompute activations in backward: long examples otherwise don't fit next to the vLLM evaluator.
        if config.get("gradient_checkpointing"):
            base = replace(base, gradient_checkpointing=True)
        training = output / "training"
        checkpoint = max((path.parent for path in training.glob("step-*/checkpoint.json")), default=None)
        if checkpoint is None:
            self.backend = StudentBackend.start(base, lora, training, runtime, seed=config["seed"],
                                                optimizer_options=optimizer)
        else:
            self.backend = StudentBackend.restore(checkpoint, base, training, runtime)
        self.vllm = None  # "eval_backend": "vllm" grades Reward with vLLM instead of Transformers generate
        if config.get("eval_backend", "transformers") == "vllm":
            from student.vllm_eval import VLLMEvaluator
            self.vllm = VLLMEvaluator(model_dir, config["dtype"], lora.rank, config.get("eval_samples", 4),
                                      config.get("vllm_gpu_memory", 0.35), config.get("vllm_merge", False))
        state = self.backend.state
        steps = log[-1]["student"]["global"]["steps"] if log else 0
        ahead = state is not None and int(state.round.id) == len(log)
        if (ahead and not self.request_path(len(log)).is_file()
                or state is not None and int(state.round.id) > len(log)
                or not ahead and (state.progress.steps if state else 0) != steps):
            raise ValueError("Student checkpoint and controller log are out of sync")

    def request_path(self, turn):
        return self.output / "rounds" / f"{turn:08d}" / "request.json"

    def should_stop(self, turn):
        state = self.backend.state
        return self.stop() or bool(state and state.finished and int(state.round.id) < turn)

    def reward_ids(self, rows):
        return [row["id"] for row in rows[:self.reward_limit]]

    def measure(self, name, ids, output, *, base_only=False):
        if self.vllm:
            return self.vllm.evaluate(self.backend.student, ids, output, seed=self.reward_seed, base_only=base_only)
        report = self.backend.reward(name, ids, output, seed=self.reward_seed, batch_size=self.reward_batch_size,
                                     base_only=base_only, stop_requested=self.stop)
        return report if report["status"] == "completed" else None

    def baseline(self, subject, ids):
        return self.measure(subject, ids, self.output / "baseline" / subject, base_only=True)

    def round(self, turn, subject, strategy, ids, reward_ids):
        request = self.request_path(turn)
        request.parent.mkdir(parents=True, exist_ok=True)
        frozen_json(request, {"round": turn, "subject": subject, "strategy": strategy,
                              "training_ids": ids, "reward_ids": reward_ids})
        state = self.backend.state
        finished_round = state and state.round.id == str(turn) and state.round.stop_reason is not None
        if strategy != "none" and not finished_round:
            result = self.backend.train(str(turn), [(qid, strategy) for qid in ids], **self.training)
            if result.metrics["status"] != "completed":
                return None
        state = self.backend.state
        report = self.measure(str(turn), reward_ids, request.parent / "reward")
        if report is None:
            return None
        checkpoint = self.output / "training" / f"step-{state.progress.steps:08d}" if state else None
        summary = {
            "round": _metrics(state.round.progress) if state and state.round.id == str(turn) else None,
            "global": _metrics(state.progress) if state else {"steps": 0, "questions": 0,
                                                             "sequence_tokens": 0, "supervised_tokens": 0},
            "training_finished": bool(state and state.finished), "reward": report,
            "checkpoint": checkpoint.relative_to(self.output).as_posix()
            if checkpoint and (checkpoint / "checkpoint.json").is_file() else None,
        }
        return {"accuracy": report["accuracy"], "student": summary}
