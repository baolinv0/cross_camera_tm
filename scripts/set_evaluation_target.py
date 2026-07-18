import json,subprocess,sys
from af3_common import ROOT,WF,git_head,read_json,utc_now,write_json
def main():
 status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True);allowed=('workflow/run/','workflow/evidence/');bad=[x[3:] for x in status.splitlines() if not x[3:].startswith(allowed) and x[3:] not in {'workflow/06_RISK_ACCEPTANCE.json','workflow/07_WORKFLOW_STATE.json','workflow/08_FINDING_REGISTRY.json'}]
 if bad:print(f'FAIL: uncommitted product/spec changes: {bad}',file=sys.stderr);return 1
 fp=json.loads(subprocess.check_output([sys.executable,'scripts/repo_fingerprint.py'],cwd=ROOT,text=True));target=git_head();s=read_json(WF/'07_WORKFLOW_STATE.json');s.update({'phase':'CRITIC','evaluation_target_sha':target,'evaluation_target_fingerprint_sha256':fp['combined_sha256'],'current_head_sha':target,'updated_at_utc':utc_now()});write_json(WF/'07_WORKFLOW_STATE.json',s);print(f'EVALUATION TARGET: {target}');return 0
if __name__=='__main__':raise SystemExit(main())
