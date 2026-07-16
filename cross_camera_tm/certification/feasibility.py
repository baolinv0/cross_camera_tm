from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor


def _luma(x): return .2126*x[:, :1]+.7152*x[:,1:2]+.0722*x[:,2:3]


class TMFeasibilityScorer:
    def __init__(self, min_gain=.5,max_gain=2.,eps=1e-5): self.min_gain,self.max_gain,self.eps=min_gain,max_gain,eps
    def __call__(self, baseline: Tensor, candidate: Tensor, teacher_level=2) -> tuple[float,dict]:
        a=baseline.unsqueeze(0) if baseline.ndim==3 else baseline; b=candidate.unsqueeze(0) if candidate.ndim==3 else candidate
        gain=(_luma(b)/_luma(a).clamp_min(self.eps)).clamp(0,10)
        smooth=float((gain-F.avg_pool2d(gain,5,1,2)).abs().mean())
        out=float(((gain<self.min_gain)|(gain>self.max_gain)).float().mean())
        bins=torch.linspace(0,1,65,device=a.device); centers=[]
        ly0,ly1=_luma(a),_luma(b)
        for lo,hi in zip(bins[:-1],bins[1:]):
            m=(ly0>=lo)&(ly0<hi); centers.append(ly1[m].mean() if m.any() else torch.tensor(float("nan"),device=a.device))
        vals=torch.stack(centers); vals=vals[~vals.isnan()]
        violations=float((vals[1:]<vals[:-1]-.005).float().mean()) if vals.numel()>1 else 0.
        score=max(0.,min(1.,1-2*smooth-2*out-3*violations))
        if teacher_level==1: score=max(score,.97 if out==0 else score)
        return score,{"gain_smoothness":smooth,"gain_out_of_range_ratio":out,"monotonicity_violations":violations}
