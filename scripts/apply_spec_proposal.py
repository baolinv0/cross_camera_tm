from __future__ import annotations
import csv,shutil,tempfile
from datetime import datetime,timezone
from pathlib import Path
from af3_common import ROOT,WF,git_branch,git_head,read_json,sha256,utc_now,write_json
from validate_spec_proposal import main as validate
TARGETS=['01_SPEC_BASELINE.json','02_ORIGINAL_REQUIREMENTS.md','03_ACCEPTANCE_MATRIX.csv','04_VERIFICATION_PLAN.json','07_WORKFLOW_STATE.json','SOURCE_MANIFEST.json']
def bullets(xs):return '\n'.join(f'- {x}' for x in xs) if xs else '- None.'
def restore(a):
 for n in TARGETS:
  src=a/n;dst=WF/n
  if src.exists():shutil.copy2(src,dst)
  elif dst.exists():dst.unlink()
def main():
 if validate()!=0:return 1
 pp=WF/'draft/SPEC_PROPOSAL.json';ap=WF/'draft/HUMAN_APPROVAL.json';p=read_json(pp);a=read_json(ap);d=sha256(pp);expected=f"APPROVE SPEC {p['proposal_id']} AS {p['spec_version']} SHA256 {d}"
 if not(a.get('status')=='APPROVED' and a.get('approved_by_type')=='HUMAN' and a.get('proposal_id')==p.get('proposal_id') and a.get('spec_version')==p.get('spec_version') and a.get('proposal_sha256')==d and a.get('statement')==expected):raise SystemExit('Human approval missing/mismatched or proposal changed')
 archive=WF/'archive'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ');archive.mkdir(parents=True)
 for n in TARGETS:
  if (WF/n).exists():shutil.copy2(WF/n,archive/n)
 shutil.copy2(pp,archive/'APPROVED_SPEC_PROPOSAL.json');shutil.copy2(ap,archive/'HUMAN_APPROVAL.json')
 stage=Path(tempfile.mkdtemp(prefix='af3-',dir=WF))
 try:
  req=f"""---
document_id: AF3-REQUIREMENTS
document_version: {p['spec_version']}
status: FROZEN
proposal_id: {p['proposal_id']}
proposal_sha256: {d}
---

# Original Requirements

## Goal

{p['goal']}

## Core decision question

{p['core_decision_question']}

## Mandatory requirements

{bullets([f"`{x['id']}`: {x['text']}" for x in p['mandatory_requirements']])}

## Optional requirements

{bullets([f"`{x['id']}`: {x['text']}" for x in p.get('optional_requirements',[])])}

## Non-goals

{bullets(p.get('non_goals',[]))}

## Inputs

{bullets(p.get('inputs',[]))}

## Outputs

{bullets(p.get('outputs',[]))}

## Invariants

{bullets(p.get('invariants',[]))}

## Constraints

{bullets(p.get('constraints',[]))}

## Allowed change scope

{bullets(p.get('allowed_change_scope',[]))}

## Forbidden change scope

{bullets(p.get('forbidden_change_scope',[]))}

## Deliverables

{bullets(p.get('deliverables',[]))}

## Done when

{bullets(p.get('done_when',[]))}

## Material assumptions

{bullets(p.get('material_assumptions',[]))}
"""
  (stage/'02_ORIGINAL_REQUIREMENTS.md').write_text(req,encoding='utf-8')
  with (stage/'03_ACCEPTANCE_MATRIX.csv').open('w',newline='',encoding='utf-8') as f:
   w=csv.writer(f);w.writerow(['# document_id','AF3-ACCEPTANCE']);w.writerow(['# document_version',p['spec_version']]);w.writerow(['# status','FROZEN']);w.writerow(['requirement_id','requirement_text','priority','verification_ids','pass_threshold','required_evidence','human_owner','notes'])
   for r in p['acceptance_rows']:w.writerow([r['requirement_id'],r['requirement_text'],r['priority'],';'.join(r.get('verification_ids',[])),r['pass_threshold'],';'.join(r.get('required_evidence',[])),r.get('human_owner',''),r.get('notes','')])
  write_json(stage/'04_VERIFICATION_PLAN.json',{'document_id':'AF3-VERIFICATION','document_version':p['spec_version'],'status':'FROZEN','schema_version':3,**p['verification_plan']})
  bindings={k:{'path':f'workflow/{n}','sha256':sha256(stage/n)} for k,n in [('requirements','02_ORIGINAL_REQUIREMENTS.md'),('acceptance_matrix','03_ACCEPTANCE_MATRIX.csv'),('verification_plan','04_VERIFICATION_PLAN.json')]}
  head=git_head();branch=git_branch()
  write_json(stage/'01_SPEC_BASELINE.json',{'document_id':'AF3-SPEC-BASELINE','document_version':'3.0.0','schema_version':3,'spec_version':p['spec_version'],'status':'FROZEN','proposal_id':p['proposal_id'],'proposal_sha256':d,'approved_by_type':'HUMAN','approved_by':a['approved_by'],'approved_at_utc':a['approved_at_utc'],'approval_statement':a['statement'],'execution_profile':'CODEX_CLOUD','base_commit_sha':head,'spec_commit_sha':'PENDING_COMMIT','task_branch':branch,'source_binding':bindings})
  write_json(stage/'07_WORKFLOW_STATE.json',{'document_id':'AF3-WORKFLOW-STATE','document_version':'3.0.0','schema_version':3,'phase':'SPEC_FROZEN_PENDING_COMMIT','spec_version':p['spec_version'],'proposal_id':p['proposal_id'],'base_commit_sha':head,'spec_commit_sha':'PENDING_COMMIT','current_head_sha':head,'task_branch':branch,'pr_number':None,'builder_round':0,'critic_round':0,'technical_evaluator':'NOT_RUN','objective_evaluator':'NOT_RUN','evaluation_target_sha':'','evaluation_target_fingerprint_sha256':'','updated_at_utc':utc_now()})
  source_paths=['AGENTS.md','workflow/00_WORKFLOW_PROTOCOL.md','workflow/01_SPEC_BASELINE.json','workflow/02_ORIGINAL_REQUIREMENTS.md','workflow/03_ACCEPTANCE_MATRIX.csv','workflow/04_VERIFICATION_PLAN.json','workflow/05_CHANGE_REQUESTS.md','workflow/06_RISK_ACCEPTANCE.json','workflow/07_WORKFLOW_STATE.json','workflow/08_FINDING_REGISTRY.json']
  entries=[]
  for rel in source_paths:
   cand=stage/Path(rel).name if (stage/Path(rel).name).exists() else ROOT/rel;entries.append({'path':rel,'sha256':sha256(cand),'required':True})
  entries.append({'path':'workflow/SOURCE_MANIFEST.json','sha256':'SELF_NOT_HASHED','required':True})
  write_json(stage/'SOURCE_MANIFEST.json',{'document_id':'AF3-SOURCE-MANIFEST','document_version':'3.0.0','schema_version':3,'repository':'SET_FROM_GIT_REMOTE_OR_PR_METADATA','base_commit_sha':head,'spec_commit_sha':'PENDING_COMMIT','task_branch':branch,'current_head_sha':head,'spec_version':p['spec_version'],'proposal_sha256':d,'sources':entries})
  for n in ['02_ORIGINAL_REQUIREMENTS.md','03_ACCEPTANCE_MATRIX.csv','04_VERIFICATION_PLAN.json','07_WORKFLOW_STATE.json','SOURCE_MANIFEST.json','01_SPEC_BASELINE.json']:shutil.copy2(stage/n,WF/n)
  from validate_frozen_spec import main as vf
  from validate_source_manifest import main as vm
  if vf()!=0 or vm()!=0:restore(archive);raise SystemExit('Generated spec failed validation; restored')
 finally:shutil.rmtree(stage,ignore_errors=True)
 print('SPECIFICATION APPLIED');return 0
if __name__=='__main__':raise SystemExit(main())
