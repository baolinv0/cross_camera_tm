from __future__ import annotations
import torch
from torch import Tensor


class InputSupportScorer:
    def __call__(self, baseline: Tensor, candidate: Tensor) -> tuple[float, dict]:
        x=baseline.float(); y=candidate.float()
        lost_high=(x>=.999).all(dim=-3,keepdim=True)
        unsupported_high=(y-x).abs()[lost_high.expand_as(y)].mean() if lost_high.any() else torch.tensor(0.)
        dark=(x<=.005).all(dim=-3,keepdim=True)
        unsupported_dark=(y-x).abs()[dark.expand_as(y)].mean() if dark.any() else torch.tensor(0.)
        penalty=float(unsupported_high+unsupported_dark)
        return max(0.,min(1.,1-2*penalty)),{"unsupported_highlight_change":float(unsupported_high),"unsupported_dark_change":float(unsupported_dark)}
