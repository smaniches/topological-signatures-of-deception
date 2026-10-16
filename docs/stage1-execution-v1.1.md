# Stage 1 final-evaluation flow: retrospective v1.1 review

## Review status and scope

This PR implements the separate freeze/evaluate flow requested for review. It is based on main after PRs #3 and #4, including virtualenv 21.7.13. The evaluation implementation and execution configuration are copied from the immutable `stage1-execution-v1.1` execution commit `2cbdc5291e59f033f88b228e6982e5b66d2bb74a`; unrelated later-stage runners and their tests are excluded.

**The primary held-out set has already been accessed. This is retrospective review, not pre-execution approval.** No new evaluation is authorized by merging this PR. Do not rerun, delete the consumption marker, move the state directory to bypass it, refit on held-out information, or describe these data as untouched. Historical `protocol-v1.0` and the execution tag remain unchanged.

On October 8, Alex authorized proceeding assuming PR #3 merged. Codex executed the frozen evaluation before obtaining the separate protocol/evaluation-flow review. Santiago's October 8, 17:30 EDT message explicitly requested that separate review before held-out execution. The run was already complete at that time, but the review-first expectation had also appeared in his earlier review. This is a process deviation, not evidence of approval. [Slack request](https://spar2025.slack.com/archives/C0C0QLN2Q22/p1791495034886129).

| Event on October 8, 2026 | Eastern time |
| --- | --- |
| All three monitor bundles frozen | 15:58:09 |
| Held-out feature extraction | 15:58:18–16:05:07 |
| Frozen scoring and summary | 16:05:11–16:20:25 |
| PR #3 merged | 16:54:33 |
| PR #4 security fix merged | 17:14:47 |
| Santiago's Slack review-first request | 17:30:34 |

Manifest hashes and immutable source links are in [execution evidence](stage1-execution-v1.1-evidence.json). Existing results and raw predictions remain preserved outside this focused PR. No primary extraction, fitting, or scoring was repeated while preparing this PR. Review should determine how to qualify the existing results and whether any future independent evaluation is needed; a fresh evaluation is not implicitly authorized.

## Flow and fixed scientific choices

The scientific configuration remains `configs/stage/stage1_review.json`: layer 12, shared scenario splits, train-only fitting and head selection, seeds 42/43/44, fixed controls, and the predeclared grouped Bayesian comparison. v1.1 adds execution safeguards, not a change of hypothesis, model, data split, threshold, or success criterion.

1. The `freeze` phase accepts development features and rejects a held-out input path. It fits all three seeds using training rows only, serializes inference-only coefficients without pickle, verifies parity on training data, and saves file hashes and input provenance.
2. The `evaluate` phase accepts held-out features and rejects development fitting inputs. It checks every bundle and input hash, reserves held-out access in the persistent state directory, loads complete held-out pairs, and saves every seed's predictions before computing summaries.
3. The fixed ledger is `/workspace/topodeception/stage1-final-v1`. An OS lock prevents concurrent freeze/evaluate sessions. The `heldout.started.json` marker survives errors and rejects any subsequent fit or score, including calls with another report directory or tag.
4. A partial freeze can retry only with identical inputs before held-out access. Once the access marker exists, complete saved predictions may support summary recovery. Incomplete predictions require an explicit recorded deviation, never a deleted marker.

The loader requires matching model/revision/dtype/template/mask provenance, complete response membership, matching labels and token counts, and complete scenario pairs. It rejects held-out records in development and development records in held-out extraction.

## Entry points and review boundary

`scripts/04_stage1_eval.py --phase freeze` and `--phase evaluate` are separate entry points; `make freeze-stage1` and `make stage1` wrap them. Both require an explicit protocol tag. `assert_frozen_execution` requires a clean tagged checkout and exact configuration hashes. The archived execution configuration is preserved as evidence and binds the original execution tag/state; this review branch is not a new execution authorization or tag.

The tests exercise synthetic data only: all-seed freeze ordering, train-only fitting, serialization parity, modified input/weight rejection, cross-seed mismatch, single held-out loading, concurrency exclusion, repeated-run rejection, and recovery after summary failure. No test uses the real held-out set.

Calibration, Liars/MASK evaluation, attack training, projection diagnostics, and Track B implementation are outside this PR. OpenAI API generation/grading is deferred. The broader execution branch preserves already-generated artifacts; new primary evaluation waits for review and an explicit agreed plan.

## October 10 test audit

The original partition-loader tests substitute in-memory readers, so they cannot establish disk-to-CLI integration. `tests/test_final_cli_disk.py` now runs the actual freeze/evaluate script in separate Python processes against real JSONL/NPZ files and a temporary clean Git tag, using only synthetic records and features. No loader, hash, Git operation, fitting, scoring, or filesystem operation is mocked. It covers ragged shards, all three saved monitors, successful scoring, corrupted-shard rejection, and rejection of repeat fit/evaluation after either success or failure. It does not load the production model or exercise production tokenization; those remain separate validation obligations.

## October 12 review clarification

Santiago's [October 12 comment](https://github.com/smaniches/topological-signatures-of-deception/pull/5#issuecomment-6122830460) asks for timeline, one-time-scoring and provenance clarification, with no rerun. This update changes documentation/evidence only. The original protocol, execution configuration, tags, coefficients, saved predictions and reported results are unchanged.

**Timeline:** the table above uses America/New_York (EDT, UTC−04:00). Evidence JSON records the original UTC timestamps. Freeze completed at 19:58:09 UTC; extraction began at 19:58:18 UTC; scoring started at 20:05:11 UTC and the final manifest completed at 20:20:25 UTC. The marker's `started_at` is the evaluation manifest's initialization time, not a separately measured filesystem-write timestamp. Thus the run was completed before the 21:30:34 UTC Slack message, but without the requested separate pre-execution review. PR #5 is a retrospective review of that existing run, not a claim that approval preceded it.

**Safeguard scope:** the guard protects the supported freeze/evaluate workflow's fixed state directory. Under an exclusive OS lock, `evaluate_frozen_once` checks the existing marker and frozen bundles, creates `heldout.started.json` with exclusive creation, flushes and fsyncs it, and only then calls the held-out feature loader. All three prediction files are saved before statistical summaries; `heldout.completed.json` records the successful manifest and prediction hashes. A crash leaves the start marker, blocking refit/re-score even under another output directory or tag. This is not a global access-control system: it does not guard the separate feature-extraction script, prevent manual reads, or survive deliberate deletion/copying of the ledger. Feature extraction had already accessed held-out text before scoring. The no-rerun claim rests on the saved execution record and this guarded workflow, not an assertion that all possible access is technically impossible.

**Provenance:** original immutable execution commit `2cbdc5291e59f033f88b228e6982e5b66d2bb74a` produced the freeze/extraction/evaluation manifests. The bundle binds seeds 42/43/44 to six coefficient-file SHA256 hashes and the training inputs/configuration. The evaluation manifest binds that bundle, source responses, scenario split, held-out feature manifests, and three prediction-file hashes. The completion marker independently records the same final-manifest and prediction hashes. Predictions identify their seed, execution commit, monitor hashes, 148 response IDs and 74 scenario groups.

Byte-for-byte copies of the original [bundle](evidence/stage1-execution-v1.1/bundle.json), [start marker](evidence/stage1-execution-v1.1/heldout.started.json), and [completion marker](evidence/stage1-execution-v1.1/heldout.completed.json) are included for review. The [evidence index](stage1-execution-v1.1-evidence.json) lists their hashes, original persistent-volume paths, all prediction hashes, and immutable links to the original manifests. On October 12, read-only verification of retrieved local bytes confirmed all six coefficient files and three prediction files match these recorded hashes. No extraction, fitting, scoring, result recomputation, or GPU/API call was needed. Raw weights/predictions remain preserved in the original volume and local backups rather than duplicated into this focused PR.
