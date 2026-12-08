# Artifact coverage

These statuses describe reviewed evidence. Cloud paths below come from the launcher or Notebook defaults, except where a supplied log named the location. Current cloud sessions were outside this local audit.

| Runs | Training completed | Evaluation completed | Export and local availability | Analysis coverage |
| --- | --- | --- | --- | --- |
| E01–E10 | All ten, 100 updates each | All final Dev-64; E02 10/20/50 also complete | Exported locally in ECI backup | Endpoints and E02 curve. The other 27 intermediate checkpoints have metadata but no local scores |
| E11, E12, E13, E14 | Unverified per run; Job 3890 validation failure reported | Unverified | No result export identified | Design and reported validation metrics |
| S01, S02, S03, S04 | All four, 500 questions each | Base and four q500 states complete on Dev-30 | Kaggle `pilot-500-results.tar.gz` inspected in place; no separate extracted run tree found | Complete for q500. Intermediate training checkpoints exist without local scores |
| S05, S06, S07, S08, S09, S10 | All six, 1,000 successful updates each | Completion unverified | Kaggle `scaling-1000-results.tar.gz` contains training and validations; score export absent | Complete training dynamics and milestones. No local checkpoint accuracy |
| Upstream historical Base screening (0.6B and 1.7B) | Untrained | Archived screening and earlier mixed and full MATH evaluations | Already exported to upstream | Context; different cohorts, no duplication in this package. [Indexed baseline files](tables/upstream_baseline_context.csv) |
| ECI Base/E07 at batches 1, 2, 4 | Uses prior states | Six fixed-eight evaluations complete | Exported locally in ECI backup | Throughput |
| Colab FP16 | Two rounds with one update each | Adapter fixed-eight complete | `291k-colab-results.tgz` local | Compatibility; no paired Base |
| Kaggle FP16 validation and standalone capacity | 500-question validation retry passed; 1,000-question rank 2/4/8 reports passed; separate capacity run unverified | Standalone evaluation not applicable | Validation reports in both archives, standalone capacity report unavailable | Checkpoint and precision checks |
| Kaggle offline vLLM | Uses prior states | Base FP16 smoke reported; exact saved Notebook evaluations and LoRA outcomes unverified | No answer export found | No numerical summary |
| Formal standalone MathOnly snapshot | 475 durable updates, log through 489 | None in snapshot | `formal-mathonly-training.zip` local | Partial trace |
| Team formal Controller, fixed policies, official MATH, final Test | Completion reported by team | Completion and degradation reported by team | Final run and Test artifacts absent locally and in inspected upstream tree | Direction is team-reported, effect size and per-policy results unavailable |

## Existing records to look for

| Missing locally | Expected files and cloud locations |
| --- | --- |
| Job 3890 and any follow-up validation | ECI `~/291k/runs/batch-e11-e14/validate/gpu_validation.json` and `~/291k/student-batch-3880-20261206-235052/batch-slurm-3890.out`; analogous `batch-slurm-3891.out` / `batch-slurm-3892.out` if submitted there. Recheck instructions use `~/291k/runs/batch-e11-e14-recheck-3890-micro1` or `...-micro2`; check `validate/gpu_validation.json` under actual root. |
| E11–E14 training and evaluation | ECI `~/291k/runs/batch-e11-e14/train/{design.json,training_config.json,summary.json}`, `train/<E11–E14>/{steps.jsonl,training_summary.json,step-*/checkpoint.json}`; `evaluate/{plan.json,generation.json,summary.json}` and `evaluate/<state>/{checkpoint.json,evaluation.json,answers.jsonl}` under the default or actual recheck root. |
| E01–E10 non-E02 intermediate scores | ECI `~/291k/runs/<eval-run>/<E01–E10>-step-00{10,20,50}/{checkpoint.json,answers.jsonl,evaluation.json}` plus `<eval-run>/{plan.json,generation.json,summary.json}` if evaluated. Additional run names are unknown; the three E02 intermediate scores are already archived. |
| S01–S04 intermediate and S05–S10 evaluations | Kaggle default `/kaggle/working/pilot-500-results/<cohort>/<state>/{plan.json,generation.json,summary.json}` plus nested `<state>/{checkpoint.json,evaluation.json,answers.jsonl}`. Colab default `/content/scaling-evaluation/<cohort>/<state>/...`; overrides use `SCALING_EVAL_ROOT`. Check `scaling-eval-<cohort>-<timestamp>.zip` on either platform. Relevant extant checkpoints include q100/q250 (q252 for S02/S04) and S05–S10 q500/q750/q1000. Evaluation completion is unverified. |
| Standalone Kaggle capacity | `/kaggle/working/fp16-t4-<timestamp>/report.json` and per-profile `steps.jsonl`, including directories like `short-mb1` and `long-mb4` if those profiles were run. |
| Offline vLLM runs | `/kaggle/working/291k-offline-vllm-results` or `/content/291k-offline-vllm-results`; state directory with `plan.json`, `evaluation.json`, `answers.jsonl`, `questions.csv`, `subjects.csv`. |
| Final team results and MathOnly continuation | Under actual project root, `results/controller/final-*/{log.jsonl,base.json,student-config.json}`, relevant `steps.jsonl` and run/checkpoint manifests, and `results/test/*/{plan.json,evaluation.json,answers.jsonl,questions.csv,subjects.csv}`. A generated `compare.png` or comparison table is useful alongside those inputs. For the standalone MathOnly run, request final `rounds.json`, `training_summary.json`, `steps.jsonl` and `checkpoint.json` if finalized. The snapshot's absolute source directory is unknown. |

[Source file index](tables/sources.csv) · [Source archive integrity](tables/source_archives.csv)
