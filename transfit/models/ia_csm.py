"""CSM+Ni with the exponential Type Ia ejecta profile."""

from transfit.model_registry import CANONICAL_IA_CSM
from .csm_ni import CSMNiModel


class IaCSMModel(CSMNiModel):
    model_name = CANONICAL_IA_CSM
    _warmup_theta = (1.4, 1.2, .6, .8, .2, 100., 10000., .1, .2, .03, 2., .5, .5, 5000.)
