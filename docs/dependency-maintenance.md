# Dependency maintenance

The scientific baseline is commit `695f5c47f4148395db188b65e2e005c2e7226698`. Use the experiment's own
recorded source revision and environment manifest for historical reproduction;
do not substitute the maintenance environment for it.

This maintenance change targets the dependency alerts reported on 13 December
2026. It does not change the protocol, experiment code, model settings, saved
results, report, or poster. The PyJWT service has its own environment.

Candidate pins:
- PyJWT 2.15.1: https://pypi.org/pypi/PyJWT/2.15.1/json
- certifi 2026.11.20: https://pypi.org/pypi/certifi/2026.11.20/json
- filelock 4.3.0: https://pypi.org/pypi/filelock/4.3.0/json
- virtualenv 21.14.13: https://pypi.org/pypi/virtualenv/21.14.13/json
- python-discovery 1.6.1 (required by the new virtualenv):
  https://pypi.org/pypi/python-discovery/1.6.1/json
- aiohttp 3.14.5 and Pillow 13.0.0 match the existing main lock.

The four targeted lock records are constructed from the corresponding public
PyPI release metadata (distribution URLs, SHA-256 hashes, file sizes and upload
timestamps); all other records are unchanged. The maintenance workflow requires
the actual resolver to agree, validates the complete pilot pin set, tests the
separate authentication environment, and compares the seven saved-score closure
outputs byte for byte. These are promotion gates, not completed test results.

Known limitations: the private Dependabot advisory inventory and live AWS
deployment state have not been verified in this change. A repository patch does
not upgrade a deployed Lambda or a running container. Do not dismiss security
alerts or deploy the candidate until its verification passes and the relevant
advisories and runtime exposure have been checked. No GPU inference is needed
for the archived score check; that check does not establish full GPU replay
compatibility.

## Remaining alerts: second maintenance pass

The refreshed Dependabot inventory after PR #26 showed 16 open alerts
(10 moderate, 6 low), with zero critical or high. Each of the eight
advisories appeared in both the pilot manifest and uv.lock.

| Package | Alert IDs | Fixed release |
| --- | --- | --- |
| opentelemetry-api (tracestate and traceparent parsing) | 138, 25, 171, 52 | 1.45.2 |
| tornado (HTTP body/header parsing and redirects) | 167, 51, 165, 49, 172, 53, 166, 50 | 6.6.1 |
| multidict (reference leak) | 85, 5 | 6.9.1 |
| setuptools (Windows legacy wheel installation) | 141, 27 | 84.1.0 |

The Windows-specific setuptools issue is patched rather than dismissed:
the project supports both Linux and Windows environments. OpenTelemetry
API, SDK, OTLP exporters and proto move together to 1.45.2; semantic
conventions and the two newly required exporter packages use 0.66b2.
The resolver rejected the initial nine-package allowlist because two
exporter dependencies were missing. The subsequent run accepted exactly
the nine updated and two added records, preserving every unrelated
lockfile block byte for byte.

Resolver evidence: https://github.com/smaniches/topological-signatures-of-deception/actions/runs/49216220250

Resolved uv.lock SHA-256: `3ac65b59748f9649ed787c1786c73c81f0ec3a8ff486ffae8530170170ab5ad0`.

Advisories: https://github.com/advisories/GHSA-xcq7-p3pf-p88h,
https://github.com/advisories/GHSA-mf5v-w3w3-f6cg,
https://github.com/advisories/GHSA-r4j5-9xpp-3985,
https://github.com/advisories/GHSA-pcg2-g6cj-q92c,
https://github.com/advisories/GHSA-5cjw-f85j-cv6r,
https://github.com/advisories/GHSA-pw9p-v7r6-gx4p,
https://github.com/advisories/GHSA-54p9-h82j-f925,
https://github.com/advisories/GHSA-xmj3-9gf7-h52w.

The final patch must pass the existing maintenance and research checks;
only a refreshed Dependabot inventory establishes actual alert closure.
No alerts were dismissed. Historical environments remain recoverable at
the previously recorded scientific baseline.
