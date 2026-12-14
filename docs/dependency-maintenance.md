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
