from typing import Protocol
from torch import Tensor
from ..types import FailureCase, TeacherCandidate


class CandidateGenerator(Protocol):
    teacher_level: int
    def generate(self, baseline_image: Tensor, failure_case: FailureCase, **kwargs) -> list[TeacherCandidate]: ...
