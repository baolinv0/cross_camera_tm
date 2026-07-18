import argparse,os,platform,subprocess,time
from af3_common import ROOT,WF,git_head,read_json,sha256,utc_now,write_json
def main():
 ap=argparse.ArgumentParser();ap.add_argument('verification_id');a=ap.parse_args();plan=read_json(WF/'04_VERIFICATION_PLAN.json');c=next((x for x in plan.get('commands',[]) if x.get('id')==a.verification_id),None)
 if not c:raise SystemExit('Unknown verification ID')
 wd=(ROOT/c.get('working_directory','.')).resolve()
 if ROOT not in [wd,*wd.parents]:raise SystemExit('working directory escapes root')
 start=utc_now();t=time.monotonic();timed=False
 try:p=subprocess.run(c['command'],cwd=wd,shell=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=int(c['timeout_seconds']),env=os.environ.copy());out=p.stdout or '';code=p.returncode
 except subprocess.TimeoutExpired as x:out=(x.stdout or '')+(x.stderr or '');code=124;timed=True
 rd=WF/'run';rd.mkdir(exist_ok=True);log=rd/f"{a.verification_id}.log";log.write_text(out,encoding='utf-8');status='PASS' if code==int(c.get('expected_exit_code',0)) and not timed else 'FAIL'
 write_json(rd/f"{a.verification_id}.json",{'schema_version':3,'verification_id':a.verification_id,'status':status,'command':c['command'],'working_directory':str(wd.relative_to(ROOT)),'expected_exit_code':int(c.get('expected_exit_code',0)),'exit_code':code,'timed_out':timed,'started_at_utc':start,'ended_at_utc':utc_now(),'duration_seconds':round(time.monotonic()-t,6),'commit_sha':git_head(),'log_path':str(log.relative_to(ROOT)),'log_sha256':sha256(log),'environment':{'python':platform.python_version(),'platform':platform.platform()}});print(out,end='');print(f'{a.verification_id}: {status}');return 0 if status=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
