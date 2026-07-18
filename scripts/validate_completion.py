import csv,glob
from pathlib import Path
from af3_common import WF,fail,git_head,read_json
from validate_frozen_spec import main as vf
from validate_source_manifest import main as vm
from validate_execution_records import main as ve
from validate_traceability import main as vt
from validate_risk_acceptance import main as vr
from aggregate_findings import main as va
from validate_no_product_change import main as vn
def musts():
 rows=list(csv.reader((WF/'03_ACCEPTANCE_MATRIX.csv').open(newline='',encoding='utf-8')));i=next((i for i,r in enumerate(rows) if r and r[0]=='requirement_id'),None)
 if i is None:return set()
 h=rows[i];return {dict(zip(h,r)).get('requirement_id') for r in rows[i+1:] if r and dict(zip(h,r)).get('priority')=='MUST'}
def main():
 e=[];state=read_json(WF/'07_WORKFLOW_STATE.json');target=state.get('evaluation_target_sha') or git_head()
 for fn,label in [(vf,'frozen spec'),(vm,'source manifest'),(ve,'execution records'),(vt,'traceability'),(vr,'risk acceptance'),(va,'finding registry')]:
  if fn()!=0:e.append(f'{label} invalid')
 if state.get('evaluation_target_sha') and vn()!=0:e.append('post-target product integrity invalid')
 cps=sorted(Path(x) for x in glob.glob(str(WF/'evidence/critic_round_*.json')))
 if not cps:e.append('critic report missing')
 else:
  c=read_json(cps[-1]);
  if c.get('verdict')!='PASS_TO_EVALUATOR':e.append('latest Critic not PASS_TO_EVALUATOR')
  if c.get('reviewed_commit_sha')!=target:e.append('Critic target mismatch')
 required=musts()
 for label,path,field in [('technical',WF/'evidence/technical_evaluator.json','implementation'),('objective',WF/'evidence/objective_evaluator.json','objective_evidence')]:
  if not path.is_file():e.append(f'{label} evaluator missing');continue
  r=read_json(path);
  if r.get('verdict')!='PASS' or r.get('evaluated_commit_sha')!=target:e.append(f'{label} evaluator verdict/target invalid')
  by={x.get('requirement_id'):x for x in r.get('requirements',[])}
  for rid in required:
   x=by.get(rid)
   if not x or x.get('status')!='PASS' or not x.get(field):e.append(f'{label} evaluator missing PASS evidence for {rid}')
 accepted={x.get('finding_id') for x in read_json(WF/'06_RISK_ACCEPTANCE.json').get('accepted_findings',[])}
 for x in read_json(WF/'08_FINDING_REGISTRY.json').get('findings',[]):
  if x.get('severity')=='P2' and x.get('status') not in {'FIXED','CLOSED','NOT_A_DEFECT'} and x.get('finding_id') not in accepted:e.append(f"unaccepted P2 {x.get('finding_id')}")
 if e:return fail(e)
 print('COMPLETION: PASS');return 0
if __name__=='__main__':raise SystemExit(main())
