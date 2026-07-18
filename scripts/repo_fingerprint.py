import argparse,hashlib,json,subprocess
from pathlib import Path
from af3_common import ROOT,git_head,sha256,utc_now
EXCLUDED_PREFIXES=('.git/','.pytest_cache/','__pycache__/','workflow/evidence/','workflow/run/','workflow/archive/')
EXCLUDED_FILES={'workflow/06_RISK_ACCEPTANCE.json','workflow/07_WORKFLOW_STATE.json','workflow/08_FINDING_REGISTRY.json'}
def selected():
 try:o=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT);rels=[Path(x.decode()) for x in o.split(b'\0') if x]
 except Exception:rels=[p.relative_to(ROOT) for p in ROOT.rglob('*') if p.is_file()]
 return sorted({r for r in rels if not r.as_posix().startswith(EXCLUDED_PREFIXES) and r.as_posix() not in EXCLUDED_FILES and r.suffix not in {'.pyc','.pyo'}},key=lambda x:x.as_posix())
def build():
 h=hashlib.sha256();items=[]
 for r in selected():
  p=ROOT/r
  if not p.is_file():continue
  d=sha256(p);items.append({'path':r.as_posix(),'sha256':d,'size':p.stat().st_size});h.update(r.as_posix().encode()+b'\0'+d.encode()+b'\0')
 return {'schema_version':3,'commit_sha':git_head(),'created_at_utc':utc_now(),'combined_sha256':h.hexdigest(),'files':items}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--write');ap.add_argument('--compare');a=ap.parse_args();cur=build()
 if a.write:(ROOT/a.write).parent.mkdir(parents=True,exist_ok=True);(ROOT/a.write).write_text(json.dumps(cur,indent=2)+'\n');print(cur['combined_sha256']);return 0
 if a.compare:
  old=json.loads((ROOT/a.compare).read_text());ok=old.get('combined_sha256')==cur.get('combined_sha256');print('REPOSITORY FINGERPRINT: MATCH' if ok else 'REPOSITORY FINGERPRINT: MISMATCH');return 0 if ok else 1
 print(json.dumps(cur,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
