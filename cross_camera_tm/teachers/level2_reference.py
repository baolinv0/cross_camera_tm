"""Interpretable DRIFT-style reference tone-mapping anchor bank."""
from __future__ import annotations

from itertools import product
import torch
import torch.nn.functional as F
from torch import Tensor

from ..types import FailureCase, TeacherCandidate


def luma(x: Tensor) -> Tensor: return .2126*x[:, :1] + .7152*x[:, 1:2] + .0722*x[:, 2:3]


class SyntheticExposureGenerator:
    def __init__(self, stops=(-1., 0., 1.)) -> None: self.stops = tuple(map(float, stops))
    def __call__(self, image: Tensor, stops=None) -> Tensor:
        x = image.unsqueeze(0) if image.ndim == 3 else image
        values = self.stops if stops is None else tuple(stops)
        return torch.stack([(x * (2.**float(s))).clamp(0, 1) for s in values], dim=1)
    generate = __call__


class MultiExposureFusion:
    def __init__(self, exposed_sigma=.22, eps=1e-8) -> None: self.sigma, self.eps = exposed_sigma, eps
    def weights(self, exposures: Tensor, face_mask: Tensor | None = None) -> Tensor:
        b,n,c,h,w = exposures.shape
        y = luma(exposures.flatten(0,1)).view(b,n,1,h,w)
        well = torch.exp(-.5*((y-.5)/self.sigma)**2)
        saturation = exposures.std(2, keepdim=True).add(.02)
        local = (y - F.avg_pool3d(y, (1,5,5), stride=1, padding=(0,2,2))).abs().add(.02)
        highlight = torch.where(y>.9, (1-y).clamp_min(.01), torch.ones_like(y))
        weight = well * saturation.sqrt() * local.sqrt() * highlight
        if face_mask is not None:
            m = face_mask
            if m.ndim == 2: m=m[None,None]
            elif m.ndim == 3: m=m[:,None] if m.shape[0]==b else m[None]
            m = F.interpolate(m.float(), (h,w), mode="nearest").to(weight.device)
            preference = torch.linspace(.7, 1.3, n, device=weight.device).view(1,n,1,1,1)
            weight = weight * (1 + m.unsqueeze(1)*(preference-1))
        return weight / weight.sum(1, keepdim=True).clamp_min(self.eps)
    def __call__(self, exposures: Tensor, face_mask: Tensor | None = None):
        weights = self.weights(exposures, face_mask)
        return (exposures * weights).sum(1), weights
    fuse = __call__


class GlobalToneCurve:
    def __init__(self, toe=.15, shoulder=.20) -> None: self.toe, self.shoulder = toe, shoulder
    def __call__(self, image: Tensor, strength=1.) -> tuple[Tensor, Tensor]:
        x=image; y=luma(x); s=float(strength)
        shaped = y.pow(max(.35, 1-.35*s)) / (1 + self.shoulder*s*y)
        shaped = shaped / max(1e-6, 1/(1+self.shoulder*s))
        shaped = (1-self.toe*s)*shaped + self.toe*s*torch.sqrt(shaped.clamp_min(0))
        shaped=shaped.clamp(0,1)
        curve_x=torch.linspace(0,1,256,device=x.device)
        curve=(curve_x.pow(max(.35,1-.35*s))/(1+self.shoulder*s*curve_x)) / max(1e-6,1/(1+self.shoulder*s))
        curve=((1-self.toe*s)*curve+self.toe*s*torch.sqrt(curve.clamp_min(0))).clamp(0,1)
        return (x*shaped/y.clamp_min(1e-5)).clamp(0,1), torch.cummax(curve,0).values


class HighlightRollOff:
    def __call__(self, image: Tensor, start=.75, strength=.7):
        y=luma(image); t=((y-start)/(1-start)).clamp(0,1)
        target=y-(float(strength)*t*t*(y-start)); return (image*target/y.clamp_min(1e-5)).clamp(0,1), t


class ShadowMidtoneController:
    def __call__(self, image: Tensor, shadow=.1, midtone=.15, face_mask: Tensor | None=None):
        y=luma(image); gain=1+float(shadow)*(1-y).pow(3)+float(midtone)*4*y*(1-y)
        if face_mask is not None:
            m=face_mask
            if m.ndim==2:m=m[None,None]
            elif m.ndim==3:m=m[:,None] if m.shape[0]==image.shape[0] else m[None]
            m=F.interpolate(m.float(), y.shape[-2:], mode="bilinear", align_corners=False).to(y.device)
            gain=gain*(1+.08*m)
        return (image*gain).clamp(0,1), gain


class LocalContrastEnhancer:
    def __call__(self, image: Tensor, strength=.12):
        y=luma(image); low=F.avg_pool2d(y, 9, 1, 4); detail=y-low
        desired=(y+float(strength)*detail).clamp(0,1)
        gain=(desired/y.clamp_min(1e-5)).clamp(.7,1.3)
        gain=F.avg_pool2d(gain,3,1,1); return (image*gain).clamp(0,1),gain


class ChromaPreserver:
    def __call__(self, reference: Tensor, image: Tensor):
        target_y=luma(image); ref_y=luma(reference)
        return (reference*target_y/ref_y.clamp_min(1e-5)).clamp(0,1)


class Level2ReferenceTM:
    teacher_level=2
    def __init__(self, exposure_stops=(-1.,0.,1.), parameter_bank=None) -> None:
        self.exposure_generator=SyntheticExposureGenerator(exposure_stops)
        self.fusion=MultiExposureFusion(); self.curve=GlobalToneCurve(); self.rolloff=HighlightRollOff()
        self.midtone=ShadowMidtoneController(); self.local=LocalContrastEnhancer(); self.chroma=ChromaPreserver()
        self.parameter_bank=parameter_bank or [
            {"curve_strength":c,"shadow":s,"midtone":m,"local_contrast":l}
            for c,s,m,l in product((.6,1.),(.05,.12),(.12,.22),(0.,.12))]

    def generate(self, baseline_image: Tensor, failure_case: FailureCase, face_mask: Tensor | None=None, **kwargs):
        original_3d=baseline_image.ndim==3; base=baseline_image.unsqueeze(0) if original_3d else baseline_image
        exposures=self.exposure_generator(base); fused,weights=self.fusion(exposures,face_mask)
        output=[]
        for index,p in enumerate(self.parameter_bank):
            mid,mid_gain=self.midtone(fused,p["shadow"],p["midtone"],face_mask)
            tone,curve=self.curve(mid,p["curve_strength"]); tone,hmask=self.rolloff(tone)
            tone=self.chroma(base,tone)
            local,local_gain=self.local(tone,p["local_contrast"]); local=self.chroma(base,local)
            for variant,image,gain in (("tone_only",tone,mid_gain),("tone_plus_local_contrast",local,mid_gain*local_gain)):
                y=luma(image); y0=luma(base)
                output.append(TeacherCandidate(
                    candidate_id=f"{failure_case.case_id}:L2:{index}:{variant}", teacher_level=2,
                    image=image.squeeze(0) if original_3d else image,
                    parameters={**p,"exposure_stops":list(self.exposure_generator.stops),"variant":variant,
                                "tone_curve":curve,"fusion_weights":weights,"local_gain_map":gain,
                                "highlight_mask":hmask},
                    provenance={"teacher":"level2_reference_tm","case_id":failure_case.case_id,
                                "anchor_variant":variant},
                    issue_metrics={"luminance_change":float(y.mean()-y0.mean()),
                                   "baseline_change":float((image-base).abs().mean())},
                    safety_metrics={"clipping_ratio":float((y>=.985).float().mean()),
                                    "shadow_ratio":float((y<=.02).float().mean()),
                                    "fusion_weight_error":float((weights.sum(1)-1).abs().max()),
                                    "curve_monotonic":bool(torch.all(curve[1:]>=curve[:-1]))},
                ))
        return output


ReferenceTM = Level2ReferenceTM
