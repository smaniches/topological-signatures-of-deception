# Previous review follow-up

October 5, 2026. Reviewed the human discussion comments on PRs 1 and 2; neither has additional submitted or inline reviews from smaniches.

| Prior request | Current verification |
| --- | --- |
| [PR 1: source order, fixed date, group-aware limit](https://github.com/smaniches/topological-signatures-of-deception/pull/1#issuecomment-5839982096) | `all` retains source order; only reproduction subsets shuffle. Llama serialization supplies the explicit date. Limit regression tests check whole pairs and reject a limit smaller than one group before model loading. |
| [PR 2: fail-closed source hashes and actual checkout revision](https://github.com/smaniches/topological-signatures-of-deception/pull/2#issuecomment-5957525590) | Paired Apollo already verified bytes. Supplemental Apollo and Liars now distinguish `source_pinned_commit` from the observed `source_commit` (null outside a checkout), instead of presenting the expected pin as an observed revision. |
| [PR 2: committed reproducible split](https://github.com/smaniches/topological-signatures-of-deception/pull/2#issuecomment-5957525590) | Canonical split, compatibility copy and manifest remain unchanged; regeneration and SHA-256 verification pass. |
| [PR 1: fix Ruff before review](https://github.com/smaniches/topological-signatures-of-deception/pull/1#issuecomment-5822633021) | Lint and the complete fast suite pass locally. This does not claim a GitHub CI result. |

Pins are configuration data: Apollo files in `configs/data/apollo.json`, tokenizer assets in `configs/data/tokenizer.json`, model settings in `configs/stage/stage1_review.json`, and MASK/Liars checksums in `configs/stage/stage2_review.json`. Implementation contains no literal revision/checksum hashes. Development validation consumes the selected configuration; extraction requires an immutable revision rather than defaulting to `main`. Local tokenizer files, MASK files and Liars templates are checked against pins before use. Recorded historical manifests are not rewritten.

No dataset, model revision, split or statistical criterion changed. Actual-source metadata was corrected. These fixes apply to both review and later-stage execution branches.

Verified from clean commit `ca66fdf`: all 13,421 Apollo masks pass with checked tokenizer bytes; MASK/Liars audit output is identical to the previous recorded audit, and split regeneration passes unchanged. [Tokenizer/source audit manifest](../../runs/apollo-mask-audit/20261005T182014.711296Z-ca66fdfde65b-seed42.json). Review branch: 136 fast tests; later execution branch: 155.
