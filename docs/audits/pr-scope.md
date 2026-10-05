# PR scope

| Scope | Contents |
| --- | --- |
| This PR | Three-test protocol and decision rules; Stage 2 choices/eligibility audit; pinned Apollo adapters and masks; split verification; extraction; development comparisons, required baselines and standalone topology null; supporting results and manifests. |
| Separate execution branch (`codex/later-stage-execution`) | Final held-out runner, frozen-monitor serialization/replay, Alpaca threshold/recall execution, A1 projection, optional Track B and their tests. |

Local lint and 136 fast tests pass, including CPU extraction and the protocol-tag guard. The execution branch has 155 fast tests, including extraction-to-calibration. The eight-record pinned-8B GPU smoke verifies extraction, not detector performance.

Held-out scoring, Stage 2 evaluation and LoRA training are unrun. Final scoring requires a reviewed clean execution tag. Requiring the `check` CI status on upstream `main` needs repository-owner access.
