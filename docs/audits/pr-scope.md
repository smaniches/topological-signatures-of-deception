# October 4 review scope

Dry audit, October 5, 2026. No scientific fitting, scoring or GPU jobs were run for this cleanup.

| Disposition | Contents |
| --- | --- |
| Keep in `ae/protocol-review` | Three-test protocol and decision rules; Stage 2 choices/eligibility audit; pinned Apollo adapters and masks; split verification; extraction; development comparisons, required baselines and standalone topology null; supporting results and manifests. |
| Move to `codex/later-stage-execution` | Final held-out runner, frozen-monitor serialization/replay, Alpaca threshold/recall execution, A1 projection, optional Track B and their tests. Plans/configurations remain in the review branch. |
| Remove | Rejected score stacker and residualization APIs/tests; unused augmentation-null option (the required standalone Track A null remains); one-off seed-43 manifest-recovery script; unrelated AWS bridge status. Historical result artifacts remain unchanged and traceable to their original commits. |

The review branch retains a real CPU extraction smoke and standalone protocol-tag guard. Its lint and 136 fast tests pass. The later branch retains the extraction-to-calibration test and has 155 fast tests. Six obsolete tests were removed; nineteen later-stage tests moved. The previous eight-record pinned-8B GPU smoke remains evidence for the unchanged extraction path, not a new performance result.

The later branch starts from this scoped review branch and restores only relevant execution code, so its diff can be reviewed separately. It does not contain completed LoRA training or Stage 2 results. Final scoring still requires a separately reviewed clean execution tag. Upstream required-CI protection remains an owner setting.
