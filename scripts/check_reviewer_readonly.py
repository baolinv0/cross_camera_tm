import argparse,subprocess,sys
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pre',required=True);a=ap.parse_args();r=subprocess.run([sys.executable,'scripts/repo_fingerprint.py','--compare',a.pre]);print('REVIEWER READONLY CHECK: PASS' if r.returncode==0 else 'REVIEWER READONLY CHECK: FAIL');return r.returncode
if __name__=='__main__':raise SystemExit(main())
