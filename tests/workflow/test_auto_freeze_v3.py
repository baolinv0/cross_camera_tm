import json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def run(repo,*args):return subprocess.run([sys.executable,*args],cwd=repo,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
def test_placeholder_proposal_fails():
 p=run(ROOT,'scripts/validate_spec_proposal.py');assert p.returncode!=0
def test_self_test_passes():
 p=run(ROOT,'scripts/self_test.py');assert p.returncode==0,p.stdout
def test_p0_risk_acceptance_rejected(tmp_path):
 repo=tmp_path/'repo';shutil.copytree(ROOT,repo);p=repo/'workflow/06_RISK_ACCEPTANCE.json';d=json.loads(p.read_text());d['accepted_findings']=[{'finding_id':'CRIT-1','severity':'P0','decision':'ACCEPT','accepted_scope':'all','rationale':'bad','approved_by_type':'HUMAN','approved_by':'Owner','approved_at_utc':'2026-07-18T00:00:00Z'}];p.write_text(json.dumps(d,indent=2)+'\n');r=run(repo,'scripts/validate_risk_acceptance.py');assert r.returncode!=0
def test_reviewer_mutation_detected(tmp_path):
 repo=tmp_path/'repo';shutil.copytree(ROOT,repo);subprocess.run(['git','init','-q'],cwd=repo,check=True);subprocess.run(['git','config','user.email','t@e.c'],cwd=repo,check=True);subprocess.run(['git','config','user.name','T'],cwd=repo,check=True);subprocess.run(['git','add','.'],cwd=repo,check=True);subprocess.run(['git','commit','-qm','i'],cwd=repo,check=True);assert run(repo,'scripts/repo_fingerprint.py','--write','workflow/evidence/reviewer_pre.json').returncode==0;(repo/'AGENTS.md').write_text('mutated');assert run(repo,'scripts/check_reviewer_readonly.py','--pre','workflow/evidence/reviewer_pre.json').returncode!=0
