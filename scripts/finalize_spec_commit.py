import argparse,subprocess
from pathlib import Path
from af3_common import ROOT,WF,git_head,read_json,sha256,utc_now,write_json
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--spec-commit',default='HEAD');a=ap.parse_args();s=subprocess.check_output(['git','rev-parse',a.spec_commit],cwd=ROOT,text=True).strip();cur=git_head()
 b=read_json(WF/'01_SPEC_BASELINE.json');st=read_json(WF/'07_WORKFLOW_STATE.json');m=read_json(WF/'SOURCE_MANIFEST.json');b['spec_commit_sha']=s;st.update({'phase':'READY_FOR_BUILDER','spec_commit_sha':s,'current_head_sha':cur,'updated_at_utc':utc_now()});write_json(WF/'01_SPEC_BASELINE.json',b);write_json(WF/'07_WORKFLOW_STATE.json',st)
 m.update({'spec_commit_sha':s,'current_head_sha':cur});new=[]
 for x in m.get('sources',[]):
  path=x.get('path','')
  if path=='workflow/SOURCE_MANIFEST.json' or x.get('sha256')=='SELF_NOT_HASHED':new.append({**x,'sha256':'SELF_NOT_HASHED'})
  else:new.append({**x,'sha256':sha256(ROOT/Path(path))})
 m['sources']=new;write_json(WF/'SOURCE_MANIFEST.json',m);print(f'SPEC COMMIT FINALIZED: {s}');return 0
if __name__=='__main__':raise SystemExit(main())
