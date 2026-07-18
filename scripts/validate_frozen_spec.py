import csv
from af3_common import ROOT,WF,fail,read_json,sha256
def main():
 e=[];b=read_json(WF/'01_SPEC_BASELINE.json')
 if b.get('status')!='FROZEN':e.append('baseline not FROZEN')
 if b.get('approved_by_type')!='HUMAN':e.append('not Human approved')
 if b.get('execution_profile')!='CODEX_CLOUD':e.append('wrong execution profile')
 for k in ('requirements','acceptance_matrix','verification_plan'):
  x=b.get('source_binding',{}).get(k);
  if not x:e.append(f'missing binding {k}');continue
  p=ROOT/x['path']
  if not p.is_file():e.append(f'missing source {p}')
  elif sha256(p)!=x.get('sha256'):e.append(f'{k}: hash mismatch')
 if 'status: FROZEN' not in (WF/'02_ORIGINAL_REQUIREMENTS.md').read_text():e.append('requirements not frozen')
 rows=list(csv.reader((WF/'03_ACCEPTANCE_MATRIX.csv').open(newline='',encoding='utf-8')))
 if ['# status','FROZEN'] not in rows:e.append('acceptance not frozen')
 if read_json(WF/'04_VERIFICATION_PLAN.json').get('status')!='FROZEN':e.append('verification not frozen')
 if e:return fail(e)
 print('FROZEN SPEC: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
