import subprocess
from af3_common import ROOT,WF,fail,read_json
PREFIX=('workflow/evidence/','workflow/run/','workflow/archive/');FILES={'workflow/06_RISK_ACCEPTANCE.json','workflow/07_WORKFLOW_STATE.json','workflow/08_FINDING_REGISTRY.json'}
def allowed(p):return p.startswith(PREFIX) or p in FILES
def main():
 s=read_json(WF/'07_WORKFLOW_STATE.json');target=s.get('evaluation_target_sha');e=[]
 if not target:return fail(['evaluation target not set'])
 changed=subprocess.check_output(['git','diff','--name-only',f'{target}..HEAD'],cwd=ROOT,text=True).splitlines();bad=[p for p in changed if p and not allowed(p)]
 working=[x[3:] for x in subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).splitlines() if x and not allowed(x[3:])]
 if bad:e.append(f'post-target product/spec changes: {bad}')
 if working:e.append(f'uncommitted product/spec changes: {working}')
 if e:return fail(e)
 print('POST-TARGET PRODUCT INTEGRITY: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
