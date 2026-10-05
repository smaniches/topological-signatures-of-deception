# RunPod wrap-up — October 5, 2026

The complete pinned space-policy development extraction was retrieved over SSH from the persistent `topodeception_data` volume (`g3bk37jpzr`, EU-RO-1). Local artifact root: `/private/tmp/topodeception-week3-results/development-activations-bounded`; source responses: `/private/tmp/topodeception-week3-results/data/agreed-all.jsonl`. Shard content hashes are checked by the development loader against the extraction manifests. Original volume data was preserved.

The retrieval pod, `topodeception-review-retrieval` (`4u5p68b1hrc8yl`), ran at $0.08/hour for the transfer and was stopped afterward. The console confirmed every listed Pod at $0.00/hour compute. No GPU was started for that retrieval. Network-volume storage charges continue; the volume was not deleted.

An implementation smoke used RTX 5090 pod `7mlite7wk0pe6s` at $0.99/hour. Eight supplemental Apollo records passed the pinned 8B extraction checks; successful loading/extraction took 164 seconds. Evidence was downloaded, and the console then confirmed all eight pods at $0.00/hour compute. The displayed account balance decreased by $0.11 during the session (not an itemized compute bill). Cache and outputs remain on the existing volume. See [GPU smoke evidence](../../runs/gpu-smoke/20261005-apollo/report.json).
