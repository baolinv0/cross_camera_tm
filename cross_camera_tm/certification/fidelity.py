from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor


def _luma(x): return .2126*x[:, :1]+.7152*x[:,1:2]+.0722*x[:,2:3]


def _gradient(x):
    vertical = (x[..., 1:, :] - x[..., :-1, :]).abs().mean()
    horizontal = (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
    return .5 * (vertical + horizontal)


class FidelityScorer:
    """Tone-invariant structural fidelity; exposure changes are deliberately discounted."""
    def __call__(self, baseline: Tensor, candidate: Tensor) -> tuple[float, dict]:
        a=baseline.unsqueeze(0) if baseline.ndim==3 else baseline
        b=candidate.unsqueeze(0) if candidate.ndim==3 else candidate
        ya,yb=_luma(a),_luma(b)
        na=(ya-F.avg_pool2d(ya,7,1,3))/(F.avg_pool2d((ya-F.avg_pool2d(ya,7,1,3))**2,7,1,3).sqrt()+1e-4)
        nb=(yb-F.avg_pool2d(yb,7,1,3))/(F.avg_pool2d((yb-F.avg_pool2d(yb,7,1,3))**2,7,1,3).sqrt()+1e-4)
        structural=float((na-nb).abs().mean())
        edge=float(abs(_gradient(na)-_gradient(nb)))
        score=max(0.,min(1.,1-.35*structural-.5*edge))
        return score,{"tone_invariant_structure_error":structural,"edge_error":edge}
