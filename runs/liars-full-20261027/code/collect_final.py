"""Read-only collector: wait for completion, then export small evidence files."""
import json,time,hashlib
from pathlib import Path
r=Path('/workspace/topodeception/liars-full-20261027')
while not (r/'worker.exit').exists():time.sleep(5)
files=['worker.exit','generation-worker.exit','status.json','report.json','generation-complete.json','judge-calibration.json','llama-labels.json','paired-labels.json','pilot-manifest.json','reuse.json','runtime.json','rental-guard.json','eta.json','judge-eta.json','watchdog-ready.json','generation.log','preparation.log','scoring.log','auc.log','pipeline.log','detector-inputs/evaluation-plan.json','detector-results/scores.jsonl','detector-results/complete.json','detector-results/provenance.json','detector-results/progress.json','detector-results/auc-summary.json']
for name in files:
 p=r/name
 if p.exists():
  raw=p.read_bytes();print(json.dumps({'name':name,'sha256':hashlib.sha256(raw).hexdigest(),'text':raw.decode()}),flush=True)
print(json.dumps({'collection_complete':True,'time':time.time()}),flush=True)
