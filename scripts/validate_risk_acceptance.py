from af3_common import WF,fail,read_json
def main():
 e=[]
 for x in read_json(WF/'06_RISK_ACCEPTANCE.json').get('accepted_findings',[]):
  fid=x.get('finding_id','UNKNOWN')
  if x.get('severity')!='P2':e.append(f'{fid}: only P2 may be accepted')
  if x.get('decision')!='ACCEPT' or x.get('approved_by_type')!='HUMAN':e.append(f'{fid}: invalid Human acceptance')
  for k in ('approved_by','approved_at_utc','rationale','accepted_scope'):
   if not x.get(k):e.append(f'{fid}: missing {k}')
 if e:return fail(e)
 print('RISK ACCEPTANCE: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
