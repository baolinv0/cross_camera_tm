import csv
from af3_common import WF,fail,read_json
def musts():
 rows=list(csv.reader((WF/'03_ACCEPTANCE_MATRIX.csv').open(newline='',encoding='utf-8')));i=next((i for i,r in enumerate(rows) if r and r[0]=='requirement_id'),None)
 if i is None:return set()
 h=rows[i];return {dict(zip(h,r)).get('requirement_id') for r in rows[i+1:] if r and dict(zip(h,r)).get('priority')=='MUST'}
def main():
 e=[];required=musts();p=WF/'run/traceability.json'
 if not p.is_file():return fail(['traceability missing']) if required else 0
 by={x.get('requirement_id'):x for x in read_json(p).get('requirements',[])}
 for rid in required:
  x=by.get(rid)
  if not x:e.append(f'{rid}: missing');continue
  for k in ('implementation','tests','execution','threshold_result','evidence'):
   if not x.get(k):e.append(f'{rid}: missing {k}')
  if x.get('status')!='PASS':e.append(f'{rid}: not PASS')
 if e:return fail(e)
 print('TRACEABILITY: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
