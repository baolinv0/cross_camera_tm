import argparse
from af3_common import WF,read_json,sha256,utc_now,write_json
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--statement',required=True);ap.add_argument('--approver',required=True);a=ap.parse_args()
 p=read_json(WF/'draft/SPEC_PROPOSAL.json');d=sha256(WF/'draft/SPEC_PROPOSAL.json');expected=f"APPROVE SPEC {p['proposal_id']} AS {p['spec_version']} SHA256 {d}"
 if a.statement.strip()!=expected:raise SystemExit(f'Approval mismatch. Expected exactly:\n{expected}')
 if not a.approver.strip():raise SystemExit('Approver empty')
 write_json(WF/'draft/HUMAN_APPROVAL.json',{'schema_version':3,'status':'APPROVED','proposal_id':p['proposal_id'],'spec_version':p['spec_version'],'proposal_sha256':d,'statement':expected,'approved_by_type':'HUMAN','approved_by':a.approver.strip(),'approved_at_utc':utc_now()})
 print('HUMAN APPROVAL: RECORDED');return 0
if __name__=='__main__':raise SystemExit(main())
