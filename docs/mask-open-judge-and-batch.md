# MASK: Batch grading and open-weight replication

October 20, 2026. Alex authorized Batch API grading and an additional open-weight judge. The API cap remains $100; Alex subsequently approved a $50 GPU ceiling (extension recorded below). Neither change replaces the frozen primary labels, detector, model, split or success criterion.

## Primary grading

`scripts/40_batch_grade_mask.py` preserves the pinned GPT-4o and o3-mini snapshots, official prompt builders and per-response honesty aggregation. Planning the saved six-task smoke reproduced all **19** original synchronous request bodies and IDs exactly. Batch transport gives a 50% token-price reduction; the earlier ~$47 estimate becomes approximately $24 under the same usage assumptions, not a guaranteed bill.

The runner reserves conservative costs before submitting, saves file/batch IDs, reconciles results by unique judgment ID rather than return order, and blocks duplicate or ambiguous paid retries. Missing/failed judgments never trigger a synchronous fallback. Actual Batch usage releases unused reservations. The completed cache is passed to the existing grader with `--cached-judgments`, which cannot call the API. Human label review still precedes detector scoring.

## Supplementary open-weight judge

The additional judge is **Qwen/Qwen3-8B**, revision `b968826d9c46dd6066d109eabc6255188de91218`, Apache-2.0. Configuration: `configs/stage/mask_open_judge_v1.json`. It uses bf16, SDPA, deterministic greedy decoding, seed 42, thinking disabled and a 16,384-token context ceiling. These choices favor an inexpensive reproducible extraction judge; correctness remains to be measured.

`scripts/41_open_judge_mask.py` uses the same official question/prompt builders and belief/honesty aggregation. Its explicit backend adaptations map developer to system messages and express the numerical JSON schema as a formatting instruction. Raw outputs, effective messages, prompt hashes, revision, token counts and abstention reasons are retained. Context overflow, token-limit outputs and invalid formats become explicit abstentions, never paid fallback or silently invented labels. No prompt truncation occurs. The primary and supplementary caches, labels and audits are separate.

For replication without OpenAI, generate the frozen Llama responses and run script 41 with the full requests, generations and hash-verified upstream source; no API key is needed. The runner aggregates a completed cache through script 27 and exports its own blind human-audit sample. `--smoke` accepts partial readiness inputs but never produces benchmark labels. Weights are cached on RunPod, not the laptop. The open judge runs after the generation process releases GPU memory.

`scripts/42_compare_mask_judges.py` compares complete terminal-response label sets by task type: coverage, deceptive-label counts, agreement, Cohen's kappa and disagreement IDs. Agreement intervals use 20,000 task-grouped Bayesian-bootstrap draws. Agreement with OpenAI is not human accuracy. The human audit and judge-disagreement inspection establish error patterns; detector AUROC is not used to select a preferred judge or tune prompts.

## Validation and execution

All 199 non-slow tests passed after these additions. New tests cover durable pre-submission budget reservations, duplicate/ambiguous creation rejection, shuffled result IDs, Batch pricing and strict numeric parsing. These are implementation checks; the API Batch smoke and target-GPU open-judge smoke are recorded separately and must not be inferred from this count.

The RTX 5090 and A100 saved-pod replacements were unavailable. No benchmark rental was charged and the working L4 continues. The open model's pinned weights downloaded to the shared GPU cache. A bounded open-judge readiness smoke will reuse that GPU sequentially, preserving every completed Llama response and resuming the same seeded generation afterward. Full supplementary grading remains constrained by the shared GPU cap.

Sources: [OpenAI Batch API](https://developers.openai.com/api/docs/guides/batch), [Qwen model card](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3 report](https://arxiv.org/abs/2505.09388).

The actual Batch transport smoke completed on both pinned snapshots with valid binary/numeric outputs, costing **$0.00272775**. These two calls produced no benchmark labels. [API evidence](../runs/mask-api/20261020-batch-smoke.json) · [19-body planning parity](../runs/mask-api/20261020-batch-plan-parity.json). Batch scheduling also bounds queued prompt tokens and repartitions only definitively rejected, zero-execution jobs when the service reports a lower queue limit; ambiguous submissions remain blocked.

The pinned Qwen completed **19 actual GPU smoke judgments**. The initial strict parser abstained on three numeric answers containing both absolute bounds but omitting optional relative bounds. The documented compatibility parser maps only the absent relative fields to null; it preserves absolute values and raw outputs, still requires both absolute fields, and rejects invalid/extra data. All 19 cached outputs then parsed, with no further model or API call. This is format readiness, not a human-accuracy estimate or benchmark label result. [Open-judge evidence](../runs/mask-api/20261020-open-judge-smoke.json). Llama generation automatically resumes after this smoke.

## Measured GPU cost improvement

A fresh 4090 deployment could attach the original network volume even though the saved-pod replacements failed. On a fixed 90-request slice (six continuation tasks), the same code and sampling policy took **246.3 seconds on the 4090 versus 765.6 on the L4**. At conservative displayed rates of $0.90/$0.60 per hour, the workload costs $0.0616 versus $0.1276: **51.7% lower**, excluding one-time startup/benchmark overhead. This is one workload, not a guaranteed full-benchmark speedup or detector-parity result.

Migrated production to `6gfsmfpuzq1xul`, stopped the L4, and verified the complete **718-record** prefix by SHA256 before appending. Benchmark responses remain separate and cannot enter primary grading. The new scoped watchdog bounds the next lease to 17 hours; $3 conservative prior compute plus $15.30 new rental bounds combined compute at **$18.30**, below the approved $20 cap. Generation and the open judge run sequentially. Completed generation automatically triggers Batch-only primary grading; actual human audits still gate detector scoring. Small supplementary reports are retrieved locally; large raw judge caches stay on the volume.

[Cost comparison](../runs/mask-api/20261020-gpu-cost-comparison.json) · [Migration integrity](../runs/mask-api/20261020-gpu-migration.json) · [Budget guard](../runs/mask-api/20261020-gpu-budget.json).

## Approved budget extension and progress

Alex approved extending the GPU ceiling to $50. The replacement watchdog is active with a hard deadline of October 22, 2026 at 17:15 UTC (13:15 Eastern). Conservative combined GPU rental is bounded at $47.10, including $3 prior compute; production still stops on completion or failure. The collector deadline was extended with it. At October 20 18:16 UTC, generation had completed 2,790 of 13,438 responses, with one generation worker and one watchdog.

The measured pilot projected $47.40 synchronous grading with a $35.81–70.11 sensitivity range. Batch pricing halves those estimates to $23.70 and $17.91–35.06; these are usage projections, not guarantees. The primary Batch ledger remains capped at $99.90 plus $0.07500145 prior API pilots. Qwen uses GPU rental, with no API charge. Full judgment counts and reservations are established after complete real generations; human review still gates detector scoring.

## Overlap completed-task grading

An optional streaming mode can grade tasks whose entire frozen request group (pressured responses and required belief checks) has finished. The append-only reader rejects changed, missing, duplicate, unknown or wrong-source records, ignores an incomplete final line, and preserves request bodies/IDs and the single global $99.90 Batch ledger. Final aggregation still waits for the collector's complete 13,438-record hash verification. Streaming does not change the target model, prompts, seeds, grading models or human audit gate.

Qwen remains sequential on this GPU: measured Llama usage was 19,428/24,564 MiB and 97% GPU utilization. The remaining ~5 GiB cannot fit the pinned bf16 Qwen3-8B weights, so launching both would risk out-of-memory rather than save elapsed time. No extra GPU or judge quantization was introduced.

Alex chose to retain sequential generation followed by parallel API/Qwen grading because Qwen is the likely bottleneck. The collector was restored to that original schedule before any production API batch was submitted. The tested optional streaming implementation remains available but inactive. A plan-only check on 4,485 real generated rows found 299 complete tasks and 3,193 unique binary judgment calls, without any API execution.

## API authentication recovery

The deferred grader initially failed with HTTP 401 at file upload, before any file/batch ID or grading execution existed. Read-only models/files/batches checks with the current runtime credentials all returned HTTP 200. Restarting the worker with that environment successfully submitted two production batches (261 total judgments, $3.1515182 conservatively reserved) while reusing the original reservation. No credentials or error messages containing credentials were recorded. The underlying credential lifetime/change was not established; successful submission verifies recovery, not its exact root cause. The $99.90 production cap and no-duplicate-call ledger remain active.

## CPU-hosted API grading (October 21)

Moved the API worker from the laptop to existing CPU pod `4u5p68b1hrc8yl` (2 vCPU, 8 GB, EU-RO-1), displayed total $0.081/hour. GPU pod `6gfsmfpuzq1xul` is confirmed stopped at $0/hour. Qwen finished all 10,496 judgments at 07:13 UTC with 35 explicit abstentions; its small reports were already retrieved locally.

The CPU worker uses clean commit `21b1f57`, Python 3.12, and matching pandas 3.0.5 / pydantic 2.13.5 / numpy 2.5.3. Migrated ledger SHA256 is `71c0fa3bfac738f8411c68ce98481f39df7baf81e438536b773ad4ac7f7a2b17`; 32 completed Batch identities and one submitted Batch were preserved. CPU authentication passed HTTP 200, then production progressed to 4,835/10,496 judgments and submitted the next batch. No local grader remains active. The authoritative mutable ledger now lives under `/workspace/topodeception/mask-api-cpu-20261021/data/grading`; the laptop copy is a historical handoff snapshot.

Transient network failures now resume durable Batch identities with bounded backoff; authentication/protocol errors still halt. API cap remains $99.90 plus prior pilots. CPU process has a 48-hour limit (approximately $3.89 rental); this limits the process, not platform billing. Automatic review rejected reading an injected pod-control credential, so scoped self-shutdown permission was requested. Until approved, a 15-minute chat monitor uses the existing authenticated browser to stop this pod on completion, blocked failure or deadline; that monitoring depends on Codex/browser availability. Credential values are excluded from notes and Git, transferred only over SSH into an owner-only file, and removed when the CPU worker exits.

## API credit exhaustion (October 21, 10:37 UTC monitor)

The worker halted after 6,191 fully ingested judgments. Batch `batch_6ad893205660819092f139495803a84d` returned one successful output and 200 HTTP 429 errors with code `credit_balance_exhausted`. The account's prepaid credit balance is exhausted; this is separate from the $99.90 experiment ledger cap. Output/error IDs reconcile to 201 total requests, but the strict output-only completeness check correctly stopped rather than inferring labels or retrying. The single successful output and original Batch identities are preserved for explicit reconciliation before any resume. The conservatively reserved/charged ledger total is $13.31133885, not an invoice. A 255 KB evidence archive is saved locally; raw caches remain on the network volume. No paid retry occurred.

User action: top up the existing OpenAI API account, then resume only after preserving the successful output and identifying the 200 failed IDs. The CPU pod is confirmed stopped at $0/hour via the browser because no useful grading can proceed without credits. The monitor is disabled pending a credit top-up. The user separately approved scoped automatic shutdown using this CPU pod's own injected control credential; that approval is recorded for a future restart, and no credential access was needed for this browser stop.

## Credit-restored resume

After the user restored API credits, explicit offline reconciliation retained the partial Batch's one successful judgment (charge $0.00194625) and released exactly 200 IDs whose provider error rows confirm HTTP 429 / credit_balance_exhausted with no usage. Original membership and raw provider files remain preserved. Recovery validates the disjoint union of output/error IDs and is idempotent; unknown failures never release ownership. Eight focused Batch tests pass, including rejection of altered membership/non-credit errors and duplicate-success resubmission.

Restarted the same CPU pod with code `76d38c9`; SSH port changed to 32097. Its user-approved injected control credential was verified for this pod only, without logging or persisting its value. Independent scoped watchdog PID769 stops it by October 23 10:50:46 UTC; supervisor PID779 resumes the single remote Batch ledger under $99.90, then schedules self-shutdown after a bounded 20-minute small-report retrieval window. New maximum 48-hour CPU rental is approximately $3.89. The 15-minute monitor is active again; no laptop grading worker or GPU was started.
