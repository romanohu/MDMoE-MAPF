"""Supervised cross-entropy and auxiliary MoE routing losses."""

import torch
import torch.nn.functional as F


def supervised_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy over explicitly supervised nodes, or all labels."""

    if loss_mask is None:
        return F.cross_entropy(logits, targets)
    if loss_mask.dtype != torch.bool:
        raise TypeError("loss_mask must be a boolean tensor")
    if loss_mask.ndim != 1 or loss_mask.shape != targets.shape:
        raise ValueError(
            "loss_mask must have the same one-dimensional shape as targets"
        )
    if not torch.any(loss_mask):
        raise ValueError("loss_mask selects no supervised labels")
    return F.cross_entropy(logits[loss_mask], targets[loss_mask])


def moe_aux_loss(
    aux: dict,
    router_z: float = 1e-3,
    entropy: float = 0.0,
) -> torch.Tensor:
    """Combined router regulariser from a model's aux dict.

    * router-z: penalises large routing logits (``logsumexp**2``).
    * entropy: optional per-node routing entropy (positive coef -> encourage
      confident routing).
    """
    router_probs = aux["router_probs"]
    router_logits = aux["router_logits"]
    z = router_logits.logsumexp(dim=-1).pow(2).mean()

    ent = -(router_probs * torch.log(router_probs.clamp_min(1e-9))).sum(-1).mean()

    return router_z * z + entropy * ent


@torch.no_grad()
def router_usage_stats(aux: dict) -> dict:
    """Scalar router-usage meters for logging (from a MoE model's aux dict).

    * ``usage_std``     -- std of mean routing probability across experts
      (0 = perfectly balanced).
    * ``usage_max``     -- largest mean routing probability of any expert.
    """
    usage = aux["router_probs"].mean(dim=0)
    return {
        "router/usage_std": float(usage.std().item()),
        "router/usage_max": float(usage.max().item()),
    }
