import subprocess,sys
from af3_common import WF,read_json
def main():
 n=0
 for c in read_json(WF/'04_VERIFICATION_PLAN.json').get('commands',[]):
  if c.get('required'):n+=subprocess.run([sys.executable,'scripts/run_and_record.py',c['id']]).returncode!=0
 return 1 if n else 0
if __name__=='__main__':raise SystemExit(main())
