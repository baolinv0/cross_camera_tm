from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor
from ..types import ProjectedTarget


def _luma(x): return .2126*x[:, :1]+.7152*x[:,1:2]+.0722*x[:,2:3]


class TMSpaceProjector:
    def __init__(self,min_gain=.6,max_gain=1.8,pixel_error_threshold=.06,
                 preference_error_threshold=.16,highlight_start=.85,eps=1e-5):
        self.min_gain,self.max_gain=min_gain,max_gain
        self.pixel_error_threshold,self.preference_error_threshold=pixel_error_threshold,preference_error_threshold
        self.highlight_start,self.eps=highlight_start,eps

    def project(self, baseline: Tensor, candidate: Tensor, semantic_masks: dict[str,Tensor] | None=None) -> ProjectedTarget:
        was3=baseline.ndim==3; a=baseline.unsqueeze(0) if was3 else baseline; b=candidate.unsqueeze(0) if candidate.ndim==3 else candidate
        ya,yb=_luma(a),_luma(b); raw=(yb/(ya+self.eps)).clamp(self.min_gain,self.max_gain)
        gain=F.avg_pool2d(raw,5,1,2)
        # Edge-aware blend keeps gain discontinuities from crossing strong content edges.
        edge=(ya-F.avg_pool2d(ya,3,1,1)).abs(); gain=torch.where(edge>.05,raw,gain)
        protect=((ya-self.highlight_start)/(1-self.highlight_start)).clamp(0,1)
        gain=1+(gain-1)*(1-protect)
        shadow=(ya/.01).clamp(0,1); gain=1+(gain-1)*shadow
        for mask in (semantic_masks or {}).values():
            m=mask
            if m.ndim==2:m=m[None,None]
            elif m.ndim==3:m=m[:,None] if m.shape[0]==a.shape[0] else m[None]
            m=F.interpolate(m.float(),a.shape[-2:],mode="bilinear",align_corners=False).to(a.device)
            gain=F.avg_pool2d(gain*m+gain.detach()*(1-m),3,1,1)
        gain=gain.clamp(self.min_gain,self.max_gain)
        projected=(a*gain).clamp(0,1)
        error=float((projected-b).abs().mean())
        xs=torch.linspace(0,1,128,device=a.device); curve=[]
        for x in xs:
            m=(ya-x).abs()<1/128; curve.append(_luma(projected)[m].mean() if m.any() else x)
        tone=torch.cummax(torch.stack(curve),0).values.clamp(0,1)
        feasibility=max(0.,min(1.,1-error/max(self.preference_error_threshold,1e-6)))
        route=self.route(error, feasibility)
        return ProjectedTarget(projected.squeeze(0) if was3 else projected,
                               gain.squeeze(0) if was3 else gain,tone,error,feasibility,
                               {"routing":route,"min_gain":self.min_gain,"max_gain":self.max_gain})

    def route(self, projection_error: float, feasibility_score: float=1.) -> str:
        if feasibility_score<=0 or projection_error>self.preference_error_threshold:return "reject"
        return "pixel" if projection_error<=self.pixel_error_threshold else "preference"

    __call__=project
