# Configurations and formal choices

## Pilot contrasts

| Runs | Training contrast | Supported inference |
| --- | --- | --- |
| E01/E02/E03 | MathOnly / Principle / Mistake, 100 matching question IDs, LR 2e-4, rank 4, alpha 8, Q/V, Prompt A | Scores 4/2/3 out of 64. Supervised tokens 44,477/48,143/47,382. This pilot cannot rank strategies reliably. |
| E04/E02/E06 | Rank 2/4/8, alpha 4/8/16, Q/V | Scores 3/2/1. Rank and alpha changed together at fixed alpha/rank. |
| E04/E05/E07 | Q/V → Q/K/V/O → attention and MLP at rank 2 | Scores 3/3/2. Allocated peak rose from 6.10 to 6.60 to 7.43 GiB. Training took 21.89/25.45/33.35 seconds. |
| E08/E02/E09 | LR 1e-4/2e-4/5e-4, Principle, rank 4, Q/V | Scores 4/2/1. Online losses 1.171/1.077/1.004. |
| E02/E10 | Student training Prompt A/B | Both score 2/64. Prompt B produced one gain and one loss; the corresponding teacher corpus was held fixed. |
| S01/S02/S03/S04 | 500 questions, LR 1e-4 or 2e-4 × accumulation 1 or 4 | At accumulation 1, scores were 3 and 4 out of 30. At accumulation 4, they were 2 and 1. Changing accumulation changed update counts from 500 to 125. |
| S05–S10 | 1,000 questions, 1×1, LR/rank/alpha variants below, Q/V, Principle, Prompt A | Every training run completed. End loss can distinguish configurations' fit to the supervised targets. Held-out accuracy remains unknown. |
| E11–E14 | Planned BF16 micro/accum 1×2, 1×4, 2×1, and 2×2 | Existing result is the reported 3890 gate failure. No learning result is assigned. |

Sources are the [original ECI configs](raw_results/manifests/eci-3880/pilot-3880), [Kaggle 500-question configs](raw_results/manifests/kaggle-500), [Kaggle 1,000-question configs](raw_results/manifests/kaggle-1000), and [normalized tables](tables/configurations.csv). All ten S-series runs use FP16 base, FP32 LoRA and AdamW with betas 0.9/0.999, epsilon 1e-8 and weight decay 0.

| Run | LR | Rank/alpha | q100 | q500 | q750 | q1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S05 | 5e-5 | 4/8 | 1.2818 | 1.0113 | 0.9744 | 0.9509 |
| S06 | 2e-5 | 4/8 | 1.4509 | 1.1297 | 1.0739 | 1.0376 |
| S07 | 2e-4 | 2/4 | 1.1301 | 0.9392 | 0.9162 | 0.9007 |
| S08 | 2e-4 | 8/16 | 1.0320 | 0.9001 | 0.8829 | 0.8703 |
| S09 | 5e-5 | 2/4 | 1.3641 | 1.0599 | 1.0146 | 0.9859 |
| S10 | 5e-5 | 8/16 | 1.1979 | 0.9733 | 0.9438 | 0.9244 |

Values are cumulative supervised-token-weighted **training loss**. Each q1000 checkpoint has 599,114 sequence tokens and 515,177 supervised tokens. Use the [scaling table](tables/scaling_results.csv) to identify the underlying checkpoint JSON files.

## Formal choices

| Formal choice | Why the evidence supports using it | What the pilots establish |
| --- | --- | --- |
| LR 2e-5 | Team selection. The 100-question pilot gave a reason to consider lower LR, and S06 completed 1,000 updates at this exact LR | S06 used Prompt A and historical Principle. There is no held-out score for S06. The 500-question LR ordering changes with accumulation. No experiment here establishes optimality. |
| Rank 4, alpha 8, Q/V with FP32 LoRA | Established configuration. Q/V limits cost given E04/E05/E07 observations | Feasible across several pilots. Neither rank 4 nor alpha 8 has isolated evidence of greater accuracy. |
| Student training Prompt B, max length 3072 | Design aligns the train and evaluation instruction. E10 verified the B training path | E02 and E10 tie on ECI Dev-64 and their checkpoint outputs differ. The cap was not tuned. |
| Effective batch 1 | Validated 1×1 path on ECI and T4. Same question and update count in a fixed-length trial | S01/S03 have higher Dev-30 scores than S02/S04 with more updates; the results cannot isolate a batch-size effect. BF16 cross-microbatch validation was incomplete. |
| AdamW defaults | Established implementation | No betas, epsilon, weight decay, or scheduler ablation. |
| 180 rounds, 25 questions, 4 Reward samples, vLLM | Team protocol and compute choices | Nominal 4,500 exposures if all rounds and budgets are used. Unique IDs and token budgets must come from round logs. |
| BF16 base in Controller configuration, FP16 adapter-compatible path on T4, FP32 trainable LoRA | Hardware feasibility | Reported and actual precision should be taken from each run config. The partial MathOnly snapshot records FP16 base, FP32 LoRA, LR 2e-5, Q/V rank 4 alpha 8, and 25-update rounds. It lacks the run's original prompt and teacher-body hash. |

The approved [Controller configuration](https://github.com/vigyansahai/291Krobotlearningproj/blob/1878360b7952b5ce0e86ed814aa9e61d538d6832/student/controller-final.json) uses BF16 and a 25-question round budget. The CLI default is 100 for --n, so the formal recipe uses --n 25. [Controller source](https://github.com/vigyansahai/291Krobotlearningproj/blob/1878360b7952b5ce0e86ed814aa9e61d538d6832/controller.py) · [Partial MathOnly run identity](raw_results/manifests/formal-mathonly-partial/rounds.json)

[compare.py](https://github.com/vigyansahai/291Krobotlearningproj/blob/1878360b7952b5ce0e86ed814aa9e61d538d6832/compare.py) computes the online Reward end accuracy as a macro-average of each subject's last up-to-five evaluations. Its Test section reads mean sample accuracy and any-correct rate from separate files. It labels any-correct as “any of 4”, so final reporting should verify sample count and completion in each actual evaluation plan. The team reports degradation for all trained policies, including official MATH solutions. The available pilots support the direction and cannot measure the official comparison or rank policies.
