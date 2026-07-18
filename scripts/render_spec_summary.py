from af3_common import WF,read_json,sha256
from validate_spec_proposal import main as validate
def bullets(xs):return '\n'.join(f'- {x}' for x in xs) if xs else '- None.'
def main():
 if validate()!=0:return 1
 p=read_json(WF/'draft/SPEC_PROPOSAL.json');d=sha256(WF/'draft/SPEC_PROPOSAL.json')
 print(f"# Specification approval summary — {p['proposal_id']}\n")
 print(f"Spec version: `{p['spec_version']}`\n\nProposal SHA-256: `{d}`")
 print(f"\n## Goal\n\n{p['goal']}\n\n## Core decision question\n\n{p['core_decision_question']}")
 for h,key in [('Mandatory requirements','mandatory_requirements'),('Optional requirements','optional_requirements'),('Non-goals','non_goals'),('Invariants','invariants'),('Constraints','constraints'),('Allowed change scope','allowed_change_scope'),('Forbidden change scope','forbidden_change_scope'),('Deliverables','deliverables'),('Done when','done_when'),('Material assumptions','material_assumptions')]:
  vals=p.get(key,[]); vals=[f"{x['id']}: {x['text']}" for x in vals] if vals and isinstance(vals[0],dict) else vals
  print(f'\n## {h}\n\n{bullets(vals)}')
 print('\n## Exact approval statement\n')
 print(f"APPROVE SPEC {p['proposal_id']} AS {p['spec_version']} SHA256 {d}")
 return 0
if __name__=='__main__':raise SystemExit(main())
