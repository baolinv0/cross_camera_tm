from __future__ import annotations
import hashlib,json,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run(repo,*args,ok=None):
 p=subprocess.run([sys.executable,*args],cwd=repo,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 if ok is not None and p.returncode!=ok:raise RuntimeError(f'{args} returned {p.returncode}\n{p.stdout}')
 return p
def valid_proposal(repo):
 p=repo/'workflow/draft/SPEC_PROPOSAL.json';d=json.loads(p.read_text());d.update({'proposal_id':'SPEC-20260718-001','status':'READY_FOR_APPROVAL','goal':'Prove workflow lifecycle.','core_decision_question':'Does the lifecycle preserve approval and evidence integrity?','mandatory_requirements':[{'id':'R-001','text':'The lifecycle shall pass its deterministic smoke command.'}],'non_goals':['No product code changes.'],'inputs':['Repository'],'outputs':['Evidence'],'invariants':['Human authority'],'constraints':['Offline'],'allowed_change_scope':['workflow evidence'],'forbidden_change_scope':['product code'],'deliverables':['Frozen spec'],'done_when':['Required command passes.'],'acceptance_rows':[{'requirement_id':'R-001','requirement_text':'The lifecycle shall pass its deterministic smoke command.','priority':'MUST','verification_ids':['V-001'],'pass_threshold':'Exit code is 0.','required_evidence':['log'],'human_owner':'','notes':''}],'verification_plan':{'commands':[{'id':'V-001','required':True,'category':'smoke','command':f'"{sys.executable}" -c "print(123)"','working_directory':'.','expected_exit_code':0,'timeout_seconds':60,'required_evidence':['log']}],'non_command_checks':[]},'material_assumptions':['Git is available.'],'unresolved_questions':[]});p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 with tempfile.TemporaryDirectory() as td:
  repo=Path(td)/'repo';shutil.copytree(ROOT,repo);subprocess.run(['git','init','-q'],cwd=repo,check=True);subprocess.run(['git','config','user.email','test@example.com'],cwd=repo,check=True);subprocess.run(['git','config','user.name','Test'],cwd=repo,check=True);subprocess.run(['git','add','.'],cwd=repo,check=True);subprocess.run(['git','commit','-qm','initial'],cwd=repo,check=True);valid_proposal(repo)
  s=run(repo,'scripts/render_spec_summary.py',ok=0).stdout.strip().splitlines()[-1];run(repo,'scripts/record_human_approval.py','--statement',s,'--approver','Human',ok=0);run(repo,'scripts/apply_spec_proposal.py',ok=0);run(repo,'scripts/validate_frozen_spec.py',ok=0)
  # mutation attack
  pp=repo/'workflow/draft/SPEC_PROPOSAL.json';j=json.loads(pp.read_text());j['goal']='MUTATED';pp.write_text(json.dumps(j,indent=2)+'\n');p=run(repo,'scripts/apply_spec_proposal.py');assert p.returncode!=0
 print('AUTO FREEZE SELF TEST: PASS');return 0
if __name__=='__main__':raise SystemExit(main())
