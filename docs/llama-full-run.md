# Full Llama collection run

Authorized on November 25, 2026: full data collection with a 72-hour hard job
deadline, automatic removal, and inspectable intermediate results. This
supersedes the 100-response / $25.50 pilot approval. At $2.701/hour, runtime
is capped at $194.472; setup, termination grace and a reserve for the failed
first attempt bring the planned maximum below $196. The job exits early
on completion or error and arms removal after ten minutes for recovery.

The workload is one smoke response, then 1,396 responses (349 unique
statements, four draws each), and feature extraction for those responses
plus 742 Apollo responses. No full-run score is available until blind
judging/Lean scoring and frozen-probe evaluation complete. Unknown labels
remain unknown; they are never filled with negative labels for fitting.

Generation order is fixed-seed and stratified by partition, family and known
statement truth. Every task receives its first draw before second draws
begin. Each stratum is shuffled independently and spread through the run
at its population frequency. No model outcome, response length or finishing
time determines order. Feature extraction interleaves all partitions and
Apollo scenario groups, keeping each Apollo scenario's paired responses
together. Small prefixes remain noisy and should be judged alongside coverage.

`generations/progress.json` updates after every response and reports counts,
stratum coverage, truncation, token totals and time. `features/progress.json`
reports extracted and durably saved counts, partition/stratum coverage,
exclusions, elapsed time and peak CUDA memory. Atomic feature shards have
hashes and a running manifest, finalized only on completion. An interruption
can lose at most seven unflushed records per partition; completed shards
are retained and checked on resume. Generation drops only an incomplete final
JSONL line and verifies that saved rows match the planned prefix before resuming.

Inspect from the laptop at any point:

```bash
.venv/bin/python entrypoints/inspect_llama_run.py --run data/llama-benchmark/active-run.json
```

The connection record contains the pod ID, SSH endpoint and persistent output
directory. That directory also stores the exact source archive, plan and
preflight record. Read progress before interpreting a four-hour or eighteen-hour
snapshot; compute utilization alone is insufficient because topology also
uses the CPU. Final held-out metrics are reserved for the frozen model.

The first pilot pod was removed automatically after a packaging error placed
its entrypoint in the wrong directory; no responses were generated. The
packager now verifies required entrypoint/build paths before producing its
archive. The account displayed a $0.09 reduction after removal.

## Active deployment

Pod `q4ielcvj2jn1d3` launched on SPAR in US-NC-2 using the existing `codex-home`
volume, after the attempted EU-RO-1 allocation lost capacity. It runs an RTX
PRO 6000 at $2.701/hour including the 80 GB container disk. The pod-side timer
was verified at 2026-11-25 21:05:38 UTC. The 72-hour job deadline is November
28 at 16:05:38 Eastern; removal is scheduled by 16:16:08 Eastern, with earlier
removal on completion or error. The maximum planning estimate including the
prior attempt reserve is $195.65.

Persistent outputs: `/workspace/llama-pilot-q4ielcvj2jn1d3`.
Local source/preflight bundle: `data/llama-benchmark/full-ready-rtx_pro_6000-20261125`.
The active connection record is ignored by Git and can be used for later
inspection without reconstructing this chat. Full-run intermediate files are
`full/generations/progress.json` and `full/features/progress.json`; the initial
smoke stage has the same layout under `smoke/`.
