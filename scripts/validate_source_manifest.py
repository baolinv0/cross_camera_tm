from af3_common import ROOT,WF,fail,read_json,sha256
def main():
 e=[];m=read_json(WF/'SOURCE_MANIFEST.json')
 for x in m.get('sources',[]):
  if x.get('sha256')=='SELF_NOT_HASHED':continue
  p=ROOT/x.get('path','')
  if not p.is_file():e.append(f'missing source: {x.get("path")}')
  elif sha256(p)!=x.get('sha256'):e.append(f'manifest hash mismatch: {x.get("path")}')
 if e:return fail(e)
 print('SOURCE MANIFEST: VALID');return 0
if __name__=='__main__':raise SystemExit(main())
