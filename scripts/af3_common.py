from __future__ import annotations
import hashlib,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WF=ROOT/'workflow'
def read_json(path:Path): return json.loads(path.read_text(encoding='utf-8'))
def write_json(path:Path,data):
 path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def sha256(path:Path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def utc_now(): return datetime.now(timezone.utc).isoformat()
def git_output(*args,default=''):
 try:
  p=subprocess.run(['git',*args],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=10,env={**os.environ,'GIT_OPTIONAL_LOCKS':'0'})
  return p.stdout.strip() if p.returncode==0 else default
 except (subprocess.TimeoutExpired,FileNotFoundError): return default
def git_head(): return git_output('rev-parse','HEAD',default='NO_GIT_HEAD')
def git_branch(): return git_output('branch','--show-current',default='DETACHED_OR_NO_GIT')
def fail(errors):
 for e in errors: print(f'FAIL: {e}',file=os.sys.stderr)
 return 1 if errors else 0
