# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure selection and tokenization helpers for reference-guided rollout replacement."""

from __future__ import annotations

from typing import Any, Optional

import torch


VALID_MODES = {"threshold", "execution_failure", "adaptive"}
VALID_TARGETS = {"first", "worst"}


def summarize_reference_groups(scores, execution, original_lengths, replaced, final_mask, answers, domain_by_row=None):
    """Report pre-replacement group quality and actual injected lengths by domain."""
    groups, width = scores.shape
    if len(answers) != groups * width or len(execution) != len(answers):
        raise ValueError("Inconsistent rollout and reference counts")
    before = scores.detach().float().cpu()
    valid = torch.as_tensor(execution).detach().cpu().reshape_as(before) > 0
    lengths = original_lengths.detach().cpu().reshape_as(before)
    taken = replaced.detach().cpu().reshape_as(before).bool()
    replaced_lengths = final_mask.sum(dim=-1).detach().cpu().reshape_as(before)
    if (taken.sum(dim=1) > 1).any():
        raise ValueError("More than one reference inserted into a group")
    names = {"python": "chart", "svg": "svg", "html": "web"}
    stats = {}
    domains = {}
    for i in range(groups):
        answer = answers[i * width]
        if any(answers[i * width + j] != answer for j in range(1, width)):
            raise ValueError("References split across more than one rollout group")
        language = str(answer).lstrip().lstrip(chr(96)).split("\n", 1)[0].strip().lower()
        key = names.get(language, "other")
        if domain_by_row is not None:
            if len(domain_by_row)!=len(answers):raise ValueError("domain count")
            group = set(domain_by_row[i*width:(i+1)*width])
            if len(group)!=1:raise ValueError("inconsistent domain")
            key = {"chart":"chart","webpage":"web","svg":"svg"}[group.pop()]
        domains.setdefault(key, []).append(i)
    for name, ids in domains.items():
        prefix = f"reference_guidance/{name}_"
        mask = taken[ids]
        active = mask.any(dim=1)
        failed = ~valid[ids].any(dim=1)
        stats[prefix + "groups"] = len(ids)
        stats[prefix + "injected"] = int(active.sum())
        stats[prefix + "all_failed"] = int(failed.sum())
        stats[prefix + "rescued_all_failed"] = int((failed & active).sum())
        stats[prefix + "zero_std_before"] = int((before[ids].amax(1) == before[ids].amin(1)).sum())
        stats[prefix + "mean_best_before"] = before[ids].amax(1).mean().item()
        stats[prefix + "hit_cap_before"] = (lengths[ids] == final_mask.size(-1)).float().mean().item()
        stats[prefix + "replaced_tokens"] = int(lengths[ids][mask].sum())
        stats[prefix + "injected_tokens"] = int(replaced_lengths[ids][mask].sum())
    return stats


def update_adaptive_threshold(
    grouped_scores: torch.Tensor,
    previous: float | None,
    quantile: float,
    ema_decay: float,
) -> float:
    if grouped_scores.ndim != 2:
        raise ValueError("grouped_scores must have shape [groups, rollouts]")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("ema_decay must be in [0, 1)")
    observed = torch.quantile(grouped_scores.max(dim=1).values.float(), quantile).item()
    return observed if previous is None else ema_decay * previous + (1.0 - ema_decay) * observed


def select_reference_targets(
    grouped_scores: torch.Tensor,
    mode: str,
    threshold: float,
    target: str,
    grouped_execution: torch.Tensor | None = None,
) -> list[tuple[int, int]]:
    if grouped_scores.ndim != 2:
        raise ValueError("grouped_scores must have shape [groups, rollouts]")
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown reference guidance mode: {mode}")
    if target not in VALID_TARGETS:
        raise ValueError(f"Unknown reference target: {target}")
    if mode == "execution_failure":
        if grouped_execution is None or grouped_execution.shape != grouped_scores.shape:
            raise ValueError("execution_failure mode requires grouped_execution matching grouped_scores")
        rescue_mask = grouped_execution.max(dim=1).values <= 0
    else:
        rescue_mask = grouped_scores.max(dim=1).values < threshold

    decisions = []
    for group_idx in torch.nonzero(rescue_mask, as_tuple=False).flatten().tolist():
        candidate_idx = 0 if target == "first" else int(torch.argmin(grouped_scores[group_idx]).item())
        decisions.append((int(group_idx), candidate_idx))
    return decisions


def build_reference_token_ids(
    tokenizer: Any,
    ground_truth: str,
    response_len: int,
    append_eos: bool = True,
    skip_truncated_gt: bool = True,
) -> tuple[Optional[list[int]], bool]:
    """Encode reference code with EOS termination and truncation protection.

    Returns ``(token_ids_or_none, was_truncated_skipped)``.
    """
    if response_len <= 0 or not ground_truth:
        return None, False
    raw_ids = list(tokenizer.encode(ground_truth, add_special_tokens=False))
    if not raw_ids:
        return None, False

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if append_eos and eos_id is not None:
        already_ends_eos = raw_ids[-1] == eos_id
        needed_len = len(raw_ids) if already_ends_eos else len(raw_ids) + 1
        if needed_len > response_len:
            if skip_truncated_gt:
                return None, True
            if response_len == 1:
                return [int(eos_id)], False
            return raw_ids[: response_len - 1] + [int(eos_id)], False
        if not already_ends_eos:
            raw_ids.append(int(eos_id))
        return raw_ids, False

    if len(raw_ids) > response_len and skip_truncated_gt:
        return None, True
    return raw_ids[:response_len], False
