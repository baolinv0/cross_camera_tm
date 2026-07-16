from __future__ import annotations
import torch
from torch import Tensor
from ..types import CertificationResult, FailureCase, TeacherCandidate
from .fidelity import FidelityScorer
from .support import InputSupportScorer
from .feasibility import TMFeasibilityScorer


def _luma(x): return .2126*x[:, :1]+.7152*x[:,1:2]+.0722*x[:,2:3]


class PseudoGTCertifier:
    def __init__(self,min_improvement=.04,min_fidelity=.7,min_support=.6,min_feasibility=.55,
                 min_domain=.5,min_learnability=.5,max_new_clipping=.01,max_chroma_drift=.08):
        self.min_improvement,self.min_fidelity,self.min_support=min_improvement,min_fidelity,min_support
        self.min_feasibility,self.min_domain,self.min_learnability=min_feasibility,min_domain,min_learnability
        self.max_new_clipping,self.max_chroma_drift=max_new_clipping,max_chroma_drift
        self.fidelity=FidelityScorer();self.support=InputSupportScorer();self.feasibility=TMFeasibilityScorer()

    def certify(self, baseline_image: Tensor, candidate: TeacherCandidate, failure_case: FailureCase,
                face_mask: Tensor|None=None, domain_score: float=1., learnability_score: float=1., **kwargs)->CertificationResult:
        a=baseline_image.unsqueeze(0) if baseline_image.ndim==3 else baseline_image
        b=candidate.image.unsqueeze(0) if candidate.image.ndim==3 else candidate.image
        ya,yb=_luma(a),_luma(b)
        if failure_case.issue_type=="face_underexposure" and face_mask is not None:
            m=face_mask
            if m.ndim==2:m=m[None,None]
            elif m.ndim==3:m=m[:,None] if m.shape[0]==a.shape[0] else m[None]
            m=torch.nn.functional.interpolate(m.float(),ya.shape[-2:],mode="nearest").to(a.device)
            improvement=float(((yb-ya)*m).sum()/m.sum().clamp_min(1))
        else: improvement=float(torch.quantile(yb.flatten(),.5)-torch.quantile(ya.flatten(),.5))
        clip0=float((ya>=.985).float().mean());clip1=float((yb>=.985).float().mean())
        shadow0=float((ya<=.02).float().mean());shadow1=float((yb<=.02).float().mean())
        ca=a/a.sum(1,keepdim=True).clamp_min(1e-5);cb=b/b.sum(1,keepdim=True).clamp_min(1e-5)
        chroma=float((ca-cb).abs().mean())
        fidelity,fdetail=self.fidelity(a,b);support,sdetail=self.support(a,b)
        feasibility,fzdetail=self.feasibility(a,b,candidate.teacher_level)
        reasons=[]
        if improvement<self.min_improvement:reasons.append("insufficient_issue_improvement")
        if clip1-clip0>self.max_new_clipping:reasons.append("new_large_area_clipping")
        if shadow1-shadow0>.03:reasons.append("new_large_area_shadow_crushing")
        if chroma>self.max_chroma_drift:reasons.append("severe_chroma_drift")
        if fidelity<self.min_fidelity:reasons.append("fidelity_gate")
        if support<self.min_support:reasons.append("input_support_gate")
        if feasibility<self.min_feasibility:reasons.append("tm_feasibility_gate")
        if domain_score<self.min_domain:reasons.append("domain_compatibility_gate")
        if learnability_score<self.min_learnability:reasons.append("learnability_gate")
        accepted=not reasons
        scores=[min(1.,max(0.,improvement/max(self.min_improvement*3,1e-5))),fidelity,support,feasibility,domain_score,learnability_score]
        confidence=float(min(scores)) if accepted else 0.
        return CertificationResult(accepted,"pixel" if accepted else "reject",confidence,
                                   max(0.,min(1.,scores[0])),fidelity,support,feasibility,
                                   max(0.,min(1.,domain_score)),max(0.,min(1.,learnability_score)),reasons)

    __call__=certify
