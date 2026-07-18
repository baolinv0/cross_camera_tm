from __future__ import annotations
import re
from af3_common import WF,fail,read_json
MARKERS=('replace with','tbd','todo','placeholder','define an exact','uninitialized','fill in','spec-replace-me','replace_with_real_command')
def scan(v,path='proposal'):
 out=[]
 if isinstance(v,str):
  if any(m in v.lower() for m in MARKERS): out.append(f'{path}: placeholder')
 elif isinstance(v,list):
  for i,x in enumerate(v): out+=scan(x,f'{path}[{i}]')
 elif isinstance(v,dict):
  for k,x in v.items(): out+=scan(x,f'{path}.{k}')
 return out
def main():
 try:p=read_json(WF/'draft/SPEC_PROPOSAL.json')
 except Exception as e:return fail([f'cannot read proposal: {e}'])
 e=[]
 if not re.fullmatch(r'SPEC-\d{8}-\d{3}',str(p.get('proposal_id',''))):e.append('invalid proposal_id')
 if not re.fullmatch(r'\d+\.\d+\.\d+',str(p.get('spec_version',''))):e.append('invalid spec_version')
 if p.get('status')!='READY_FOR_APPROVAL':e.append('status must be READY_FOR_APPROVAL')
 if p.get('execution_profile')!='CODEX_CLOUD':e.append('execution_profile must be CODEX_CLOUD')
 for k in ('goal','core_decision_question'):
  if not str(p.get(k,'')).strip():e.append(f'{k} empty')
 for k in ('mandatory_requirements','non_goals','inputs','outputs','invariants','constraints','allowed_change_scope','forbidden_change_scope','deliverables','done_when','material_assumptions','unresolved_questions'):
  if not isinstance(p.get(k),list):e.append(f'{k} must be list')
 if p.get('unresolved_questions'):e.append('unresolved_questions must be empty')
 for k in ('mandatory_requirements','deliverables','done_when'):
  if not p.get(k):e.append(f'{k} empty')
 reqs=p.get('mandatory_requirements',[])+p.get('optional_requirements',[])
 ids=[x.get('id') for x in reqs]; mids={x.get('id') for x in p.get('mandatory_requirements',[])}
 if None in ids or len(ids)!=len(set(ids)):e.append('requirement IDs missing or duplicated')
 text={x.get('id'):x.get('text') for x in reqs}
 rows=p.get('acceptance_rows',[]); rids=[x.get('requirement_id') for x in rows]
 if len(rids)!=len(set(rids)):e.append('duplicate acceptance rows')
 if mids-set(rids):e.append(f'missing acceptance rows: {sorted(mids-set(rids))}')
 plan=p.get('verification_plan',{}); commands=plan.get('commands',[]); checks=plan.get('non_command_checks',[])
 vids={x.get('id') for x in commands+checks}
 for r in rows:
  rid=r.get('requirement_id')
  if rid in mids and r.get('priority')!='MUST':e.append(f'{rid}: priority not MUST')
  if text.get(rid)!=r.get('requirement_text'):e.append(f'{rid}: requirement text mismatch')
  if not r.get('verification_ids'):e.append(f'{rid}: no verification')
  for v in r.get('verification_ids',[]):
   if v not in vids:e.append(f'{rid}: unknown verification {v}')
  if not r.get('pass_threshold'):e.append(f'{rid}: no threshold')
  if not r.get('required_evidence'):e.append(f'{rid}: no evidence')
 for c in commands:
  for k in ('id','category','command','working_directory'):
   if not str(c.get(k,'')).strip():e.append(f'command missing {k}')
  if not isinstance(c.get('timeout_seconds'),int) or c.get('timeout_seconds',0)<=0:e.append(f"{c.get('id')}: invalid timeout")
  if c.get('expected_exit_code') is None:e.append(f"{c.get('id')}: no expected exit")
 e+=scan(p)
 if e:return fail(e)
 print('SPEC PROPOSAL: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
