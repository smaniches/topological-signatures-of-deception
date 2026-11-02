"""User approved: stop only this pilot pod, never expose its credential."""
import json,time,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parent
POD='4bzemilm9u0zvi'
secrets={}
for entry in Path('/proc/1/environ').read_bytes().split(b'\0'):
 if b'=' in entry:
  k,v=entry.split(b'=',1)
  if k in (b'RUNPOD_API_KEY',b'RUNPOD_POD_ID'):secrets[k.decode()]=v.decode()
assert secrets.get('RUNPOD_POD_ID')==POD,'pod scope mismatch'
key=secrets['RUNPOD_API_KEY']
def api(query):
 req=urllib.request.Request('https://api.runpod.io/graphql',data=json.dumps({'query':query}).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=30) as r:return json.load(r)
if __name__=='__main__':
 # Read only this pod to validate the credential and exact shutdown identity.
 result=api('{ pod(input: {podId: "'+POD+'"}) { id desiredStatus } }')
 assert result.get('data',{}).get('pod',{}).get('id')==POD,'scope validation failed'
 (ROOT/'watchdog-ready.json').write_text(json.dumps({'pod':POD,'validated_at':time.time(),'status':result['data']['pod']['desiredStatus']}))
 while True:
  guard=json.loads((ROOT/'rental-guard.json').read_text())
  reason='deadline' if time.time()>=guard['deadline_epoch'] else None
  if (ROOT/'worker.exit').exists() and time.time()-(ROOT/'worker.exit').stat().st_mtime>=120:reason='worker_finished'
  if reason:
   (ROOT/'shutdown-request.json').write_text(json.dumps({'pod':POD,'reason':reason,'time':time.time()}))
   for attempt in range(20):
    try:
     result=api('mutation { podStop(input: {podId: "'+POD+'"}) { id desiredStatus } }')
     if result.get('data',{}).get('podStop',{}).get('desiredStatus')=='EXITED':
      (ROOT/'shutdown-ack.json').write_text(json.dumps({'pod':POD,'status':'EXITED','time':time.time()}));break
    except Exception:pass
    time.sleep(15)
   break
  time.sleep(10)
