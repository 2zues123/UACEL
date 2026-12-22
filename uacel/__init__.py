"""UACEL: Utility-Aware Complementary Evidence Learning."""

from uacel.base_anchor import BaseViewModel, anchor_compatibility_scores, anchor_ranking_loss, base_loss, rowspace_basis
from uacel.ccrl import CCRLModule, complementary_loss
from uacel.geocomp import GeoCompModule, decompose_readout_subspaces
from uacel.policy import UtilityPolicy, policy_loss
from uacel.utility import UtilitySupervision, build_allowed_action_sets, build_utility_supervision, candidate_logits, compute_local_utility

__all__ = [
    "BaseViewModel",
    "CCRLModule",
    "GeoCompModule",
    "UtilityPolicy",
    "UtilitySupervision",
    "anchor_compatibility_scores",
    "anchor_ranking_loss",
    "base_loss",
    "build_allowed_action_sets",
    "build_utility_supervision",
    "candidate_logits",
    "complementary_loss",
    "compute_local_utility",
    "decompose_readout_subspaces",
    "policy_loss",
    "rowspace_basis",
]
