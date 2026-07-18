from af3_common import ROOT,WF,fail,git_head,read_json,sha256
def main():
 e=[];plan=read_json(WF/'04_VERIFICATION_PLAN.json');state=read_json(WF/'07_WORKFLOW_STATE.json');target=state.get('evaluation_target_sha') or git_head()
 for c in plan.get('commands',[]):
  if not c.get('required'):continue
  vid=c['id'];p=WF/'run'/f'{vid}.json'
  if not p.is_file():e.append(f'{vid}: missing record');continue
  r=read_json(p);log=ROOT/r.get('log_path','')
  if r.get('status')!='PASS':e.append(f'{vid}: not PASS')
  if r.get('command')!=c.get('command'):e.append(f'{vid}: command mismatch')
  if not log.is_file() or sha256(log)!=r.get('log_sha256'):e.append(f'{vid}: log missing/tampered')
  if r.get('commit_sha')!=target:e.append(f'{vid}: target SHA mismatch')
 if e:return fail(e)
 print('EXECUTION RECORDS: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
