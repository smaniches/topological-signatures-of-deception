# Llama pilot preflight — 2026-11-25

Staged locally on `codex/rapid-grant-probe-integration`; no pod launched.
The payload is prepared with `entrypoints/prepare_llama_pilot.py`. It includes
both installable libraries, pinned Linux/Python 3.12 dependencies, the frozen
benchmark plan, and a hashed copy of Rapid Grant's generic automatic-removal
runner. It excludes credentials and model weights.

## Credential check

The local credential is named `HFTOKEN` in `~/.zshrc`, not `HF_TOKEN`.
On November 25, the credential passed Hugging Face authentication and an
authenticated metadata request for `config.json` at Llama revision
`0e9e39f249a16976918f6564b8830bc894c89659`. No weights were downloaded.
At launch, pass its value over SSH stdin to a mode-600 file on the pod's
ephemeral filesystem. Set `PILOT_HF_TOKEN_FILE` to that path; the job reads it,
deletes it immediately, and exports `HF_TOKEN` for Hugging Face. Never put
the token in command arguments, logs, the payload, or the persistent volume.

## Account and quote

The console showed SPAR — Persistent Homology vs Linear Probes with a
$971.01 balance. The existing `topodeception_data` network volume is in
EU-RO-1. Its existing $14/month charge continues independently.

An RTX PRO 6000 with 96GB VRAM, 283GB RAM and 28 vCPUs was available there:
$2.69/hour compute plus $0.011/hour for an 80GB container disk = $2.701/hour.
The cheaper RTX A6000 was unavailable in this volume's region at inspection.
Recheck capacity and price immediately before deployment.

| Budget | Time | Incremental cost |
| --- | --- | --- |
| Expected complete pilot | 90–180 minutes | $4.05–$8.10 |
| Planned capped case | 540-minute job + 15-minute provisioning + 10.5-minute termination allowance | $25.46 (round to $25.50) |

This includes a separate one-response generation/extraction smoke check, then
100 training-partition generations and feature extraction. It does not run
the full held-out or Apollo evaluations, or a paid judge. All-head topology
is expensive: a synthetic local 2,048-token benchmark extrapolated to all
Llama heads took roughly two CPU minutes per response. These are planning
estimates, not measured Llama GPU runtimes. The nine-hour job cap is three
times the upper estimate. Removal failure could exceed the planned ceiling;
it is not a provider-enforced dollar limit.

RunPod's [pricing documentation](https://docs.runpod.io/pods/pricing) explains
compute/storage billing and ongoing network-volume charges; the live
[deployment console](https://console.runpod.io/deploy) supplies the actual quote.

## Launch prerequisites and procedure

1. Review and commit the relevant source changes in both repositories and
   regenerate the payload. Current staged source is dirty and is exploratory.
   Resolve Linux dependencies locally first; actual CUDA installation and
   model memory/throughput must be tested in the capped smoke stage.
2. Select SPAR explicitly, verify the quoted GPU/region and persistent volume,
   and settle the container image/driver before deployment. The console's
   default template was marked deprecated. Do not use this project's older
   `ops/drive_runpod.sh`, which lacks automatic removal.
3. Immediately on SSH availability, copy the snapshotted `remote_job.sh` and
   run its `--arm-only 900` mode with `REMOTE_JOB_OUT` on the persistent volume.
   Require the pod's own RunPod ID/key and working `runpodctl`; do not forward
   Rapid Grant's account credentials. If this fails, remove the pod from the
   console immediately. The 15-minute provisioning allowance starts at billing,
   so time spent waiting for SSH must count toward it.
4. Upload and verify the payload hash, unpack it, and privately supply the HF
   credential. Set `PILOT_ROOT`, `PILOT_HF_TOKEN_FILE`, and `REMOTE_JOB_OUT`.
   Launch the snapshotted runner with `REQUIRE_AUTOSTOP=1`,
   `AUTOSTOP_GRACE_SECONDS=600`, job script
   `$PILOT_ROOT/topodeception/ops/remote_llama_pilot.sh`, and deadline `32400`.
   It must arm the pod-side timer successfully before the GPU job starts.
5. Monitor the smoke result and remaining budget, copy results during the run
   and upon completion, then request removal immediately and confirm the pod
   is gone in SPAR. The independent timer is the fallback if the laptop drops.

The remote script generates one smoke response, extracts its features, then
does the 100-response pilot. Outputs include truncation/empty counts, generation
timing, extraction timing and peak CUDA memory. Pilot error targets remain
unknown until scoring; placeholder schema labels must never be used for fitting.
Accepted prose-judge validation and local Lean scoring remain prerequisites
for scientific labels and classifier evaluation, but do not block this GPU
collection pilot. No pod should remain running while those are resolved.
