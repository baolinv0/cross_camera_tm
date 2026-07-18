import glob
from pathlib import Path
from af3_common import WF,fail,read_json,utc_now,write_json
CLOSED={'FIXED','CLOSED','NOT_A_DEFECT'}
def main():
 ps=sorted(Path(x) for x in glob.glob(str(WF/'evidence/critic_round_*.json')))
 if not ps:return fail(['no critic reports'])
 e=[];known={};hist=[];prev=set();latest={}
 for p in ps:
  r=read_json(p);latest=r;cur={x.get('finding_id') for x in r.get('findings',[])};missing=sorted(x for x in prev if x not in cur)
  if missing:e.append(f"round {r.get('round')}: missing prior findings {missing}")
  for x in r.get('findings',[]):
   if not x.get('finding_id'):e.append(f'{p.name}: missing finding_id');continue
   known[x['finding_id']]=x;hist.append({'round':r.get('round'),**x})
  prev|=cur
 for fid,x in known.items():
  if x.get('severity') in {'P0','P1'} and x.get('status') not in CLOSED:e.append(f'{fid}: unresolved blocker')
 write_json(WF/'08_FINDING_REGISTRY.json',{'document_id':'AF3-FINDING-REGISTRY','document_version':'3.0.0','schema_version':3,'updated_at_utc':utc_now(),'latest_critic_round':latest.get('round'),'latest_critic_verdict':latest.get('verdict'),'findings':list(known.values()),'history':hist})
 if e:return fail(e)
 print('FINDING REGISTRY: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
