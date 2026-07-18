from af3_common import WF,fail,git_branch,git_head,read_json
from validate_frozen_spec import main as vf
from validate_source_manifest import main as vm
def main():
 e=[]
 if vf()!=0:e.append('frozen spec validation failed')
 if vm()!=0:e.append('manifest validation failed')
 b=read_json(WF/'01_SPEC_BASELINE.json');s=read_json(WF/'07_WORKFLOW_STATE.json')
 if b.get('task_branch') not in {git_branch(),'DETACHED_OR_NO_GIT'}:e.append('branch mismatch')
 if s.get('phase') not in {'SPEC_FROZEN_PENDING_COMMIT','READY_FOR_BUILDER','BUILDER','REMEDIATION'}:e.append(f"phase not Builder-ready: {s.get('phase')}")
 if git_head()=='NO_GIT_HEAD':e.append('not in git repository')
 if e:return fail(e)
 print('PRECHECK: PASS' if b.get('spec_commit_sha')!='PENDING_COMMIT' else 'PRECHECK: PASS_WITH_WARNING');return 0
if __name__=='__main__':raise SystemExit(main())
