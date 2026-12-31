# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Implement Actor
"""

import os
from collections import defaultdict
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from ray.experimental.tqdm_ray import tqdm
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from ...protocol import DataProto, batch_collate
from ...trainer.core_algos import average_loss, compute_kl, compute_policy_loss, compute_reference_imitation_loss
from ...utils import torch_functional as VF
from ...utils.py_functional import append_to_dict
from ...utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from ...utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs
from .base import BasePPOActor
from .config import ActorConfig


try:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
except ImportError:
    pass


__all__ = ["DataParallelPPOActor"]


def _try_left_align_for_sdpa(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    response_length: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor, list[int], list[int], int]]:
    """Left-align contiguous left-padded prompts + right-padded responses so SDPA can run
    with attention_mask=None (hardware causal FlashAttention/cuDNN) on the trimmed active length.

    Mathematically exact under strictly causal attention: right-padding tokens never affect any
    earlier active token, and their own outputs are ignored via response_mask.
    Returns None if attention_mask is not strictly left-padded prompt + right-padded response.
    """
    batch_size, seqlen = input_ids.shape
    prompt_len = seqlen - response_length
    if prompt_len <= 0 or response_length <= 0:
        return None

    device = input_ids.device
    prompt_mask = attention_mask[:, :prompt_len].bool()
    resp_mask = attention_mask[:, prompt_len:].bool()
    p_lens = prompt_mask.sum(dim=1)
    r_lens = resp_mask.sum(dim=1)
    if not bool((p_lens >= 1).all().item()):
        return None

    p_cols = torch.arange(prompt_len, device=device).unsqueeze(0)
    if not torch.equal(prompt_mask, p_cols >= (prompt_len - p_lens.unsqueeze(1))):
        return None
    r_cols = torch.arange(response_length, device=device).unsqueeze(0)
    if not torch.equal(resp_mask, r_cols < r_lens.unsqueeze(1)):
        return None

    total_lens = p_lens + r_lens
    max_total_len = int(total_lens.max().item())
    # Align packed_len to a multiple of 8 for Tensor Core causal FlashAttention kernels.
    packed_len = min(seqlen, max(2, ((max_total_len + 7) // 8) * 8))

    # Token id 0 is never a Qwen-VL image/video placeholder token and is causally invisible in right-pad.
    packed_input_ids = torch.zeros((batch_size, packed_len), dtype=input_ids.dtype, device=device)
    base_pos = torch.arange(packed_len, dtype=position_ids.dtype, device=device)
    if position_ids.dim() == 3:
        packed_position_ids = base_pos.view(1, 1, packed_len).expand(position_ids.size(0), batch_size, packed_len).clone()
    else:
        packed_position_ids = base_pos.view(1, packed_len).expand(batch_size, packed_len).clone()

    p_lens_list = p_lens.tolist()
    r_lens_list = r_lens.tolist()
    for i, (p_i, r_i) in enumerate(zip(p_lens_list, r_lens_list)):
        t_i = p_i + r_i
        src_s = prompt_len - p_i
        packed_input_ids[i, :t_i] = input_ids[i, src_s : src_s + t_i]
        if position_ids.dim() == 3:
            packed_position_ids[:, i, :t_i] = position_ids[:, i, src_s : src_s + t_i]
        else:
            packed_position_ids[i, :t_i] = position_ids[i, src_s : src_s + t_i]

    return packed_input_ids, packed_position_ids, p_lens_list, r_lens_list, packed_len


def _weighted_metric_num_den(
    values: torch.Tensor,
    response_mask: torch.Tensor,
    mode: str,
    seq_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return global-reducible (numerator, denominator) weighted consistently with loss_avg_mode."""
    mask_f = response_mask.to(dtype=torch.float32)
    vals_f = values.detach().to(dtype=torch.float32)
    if seq_mask is None:
        seq_ok = torch.ones((vals_f.size(0),), dtype=torch.bool, device=vals_f.device)
    else:
        seq_ok = seq_mask.to(device=vals_f.device, dtype=torch.bool)
    if mode == "seq":
        tok_counts = mask_f.sum(dim=-1)
        valid = (tok_counts > 0) & seq_ok
        seq_means = (vals_f * mask_f).sum(dim=-1) / tok_counts.clamp(min=1.0)
        return (seq_means * valid.float()).sum(), valid.float().sum()
    eff = mask_f * seq_ok.float().unsqueeze(-1)
    return (vals_f * eff).sum(), eff.sum()


class DataParallelPPOActor(BasePPOActor):
    def __init__(
        self,
        config: ActorConfig,
        actor_module: nn.Module,
        actor_optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        """
        When optimizer is None, it is Reference Policy
        """
        super().__init__(config)
        self.rank = int(os.getenv("RANK", "0"))
        self.world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        if config.use_torch_compile:
            self.log_probs_from_logits = torch.compile(VF.log_probs_from_logits, dynamic=True)
        else:
            self.log_probs_from_logits = VF.log_probs_from_logits

    def _forward_micro_batch(self, micro_batch: dict[str, torch.Tensor], temperature: float) -> torch.Tensor:
        """
        Returns:
            log_probs: # (bs, response_len)
        """
        input_ids = micro_batch["input_ids"]
        batch_size, seqlen = input_ids.shape
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]
        responses = micro_batch["responses"]
        response_length = responses.size(-1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

        multi_modal_inputs = defaultdict(list)
        if "multi_modal_inputs" in micro_batch:
            multi_modal_inputs = batch_collate(micro_batch["multi_modal_inputs"])
            multi_modal_inputs = {key: torch.cat(value, dim=0) for key, value in multi_modal_inputs.items()}
        else:
            multi_modal_inputs = {}

        if self.config.padding_free:
            input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # (total_nnz, 1)
            input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

            # unpad the position_ids to align the rotary
            if position_ids.dim() == 3:
                position_ids_rmpad = (
                    index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                    .transpose(0, 1)
                    .unsqueeze(1)
                )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
            else:
                position_ids_rmpad = index_first_axis(
                    rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                ).transpose(0, 1)

            # for compute the log_prob
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

            # pad and slice the inputs if sp > 1
            if self.config.ulysses_size > 1:
                input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad, position_ids_rmpad, sp_size=self.config.ulysses_size
                )
                input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled, None, self.config.ulysses_size
                )

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

            # only pass input_ids and position_ids to enable flash_attn_varlen
            output = self.actor_module(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                **multi_modal_inputs,
                use_cache=False,
            )  # prevent model thinks we are generating
            logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
            logits_rmpad.div_(temperature)
            # ((total_nnz / sp) + pad)
            log_probs = self.log_probs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)

            # gather log_prob if sp > 1
            if self.config.ulysses_size > 1:
                # gather and unpad for the ulysses sp
                log_probs = gather_outputs_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)

            # pad back to (bsz, seqlen)
            full_log_probs = pad_input(
                hidden_states=log_probs.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
            )
            log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
        else:
            aligned = _try_left_align_for_sdpa(input_ids, attention_mask, position_ids, response_length)
            if aligned is not None:
                packed_input_ids, packed_position_ids, p_lens_list, r_lens_list, packed_len = aligned
                min_pred_col = min(p_lens_list) - 1
                keep_n = packed_len - min_pred_col
                forward_kwargs: dict[str, Any] = {
                    "input_ids": packed_input_ids,
                    "attention_mask": None,
                    "position_ids": packed_position_ids,
                    **multi_modal_inputs,
                    "use_cache": False,
                }
                try:
                    output = self.actor_module(**forward_kwargs, logits_to_keep=keep_n)
                except TypeError:
                    output = self.actor_module(**forward_kwargs)
                logits: torch.Tensor = output.logits
                col_offset = packed_len - logits.size(1)
                logits.div_(temperature)

                total_resp_tokens = sum(r_lens_list)
                if total_resp_tokens == 0:
                    log_probs = logits.new_zeros((batch_size, response_length))
                else:
                    active_logits = torch.cat(
                        [
                            logits[i, (p_i - 1) - col_offset : (p_i - 1) - col_offset + r_i, :]
                            for i, (p_i, r_i) in enumerate(zip(p_lens_list, r_lens_list))
                            if r_i > 0
                        ],
                        dim=0,
                    )
                    active_labels = torch.cat(
                        [responses[i, :r_i] for i, r_i in enumerate(r_lens_list) if r_i > 0],
                        dim=0,
                    )
                    flat_lp = self.log_probs_from_logits(
                        active_logits.unsqueeze(0), active_labels.unsqueeze(0)
                    ).squeeze(0)
                    non_empty_lens = [r_i for r_i in r_lens_list if r_i > 0]
                    split_iter = iter(torch.split(flat_lp, non_empty_lens, dim=0))
                    row_lps = []
                    for r_i in r_lens_list:
                        if r_i == 0:
                            row_lps.append(flat_lp.new_zeros((response_length,)))
                        else:
                            row_lp = next(split_iter)
                            if r_i < response_length:
                                row_lp = F.pad(row_lp, (0, response_length - r_i), value=0.0)
                            row_lps.append(row_lp)
                    log_probs = torch.stack(row_lps, dim=0)
            else:
                forward_kwargs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                    **multi_modal_inputs,
                    "use_cache": False,
                }
                # Avoid materializing prompt logits through lm_head when model supports logits_to_keep.
                keep_n = response_length + 1
                try:
                    output = self.actor_module(**forward_kwargs, logits_to_keep=keep_n)
                    logits = output.logits
                    logits.div_(temperature)
                    if logits.size(1) == keep_n:
                        logits = logits[:, :-1, :]
                    else:
                        logits = logits[:, -response_length - 1 : -1, :]
                except TypeError:
                    output = self.actor_module(**forward_kwargs)
                    logits = output.logits
                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                log_probs = self.log_probs_from_logits(logits, responses)  # (bsz, response_length)

        return log_probs

    def _optimizer_step(self) -> torch.Tensor:
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(self.config.max_grad_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.max_grad_norm)

        if not torch.isfinite(grad_norm):
            print("Gradient norm is not finite. Skip update.")
        else:
            self.actor_optimizer.step()

        self.actor_optimizer.zero_grad()
        return grad_norm

    @torch.no_grad()
    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        self.actor_module.eval()

        temperature = data.meta_info["temperature"]
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses"]
        non_tensor_select_keys = ["multi_modal_inputs"]

        data = data.select(select_keys, non_tensor_select_keys)
        length_sort_idx: Optional[torch.Tensor] = None
        if self.config.dynamic_batching:
            max_token_len = self.config.micro_batch_size_per_device_for_experience * data.batch["input_ids"].size(-1)
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            if not self.config.padding_free and len(data) > self.config.micro_batch_size_per_device_for_experience:
                active_lens = data.batch["attention_mask"].sum(dim=1)
                length_sort_idx = torch.argsort(active_lens, stable=True)
                data = data.index_select(length_sort_idx)
            micro_batches = data.split(self.config.micro_batch_size_per_device_for_experience)

        log_probs_lst = []
        if self.rank == 0:
            micro_batches = tqdm(micro_batches, desc="Compute log probs", position=1)

        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            log_probs = self._forward_micro_batch(model_inputs, temperature=temperature)
            log_probs_lst.append(log_probs)

        log_probs = torch.concat(log_probs_lst, dim=0)

        if self.config.dynamic_batching:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
        elif length_sort_idx is not None:
            inv_idx = torch.empty_like(length_sort_idx)
            inv_idx[length_sort_idx] = torch.arange(length_sort_idx.numel(), device=length_sort_idx.device)
            log_probs = log_probs[inv_idx.to(log_probs.device)]

        return log_probs

    def update_policy(self, data: DataProto) -> dict[str, Any]:
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid slient error
        select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]
        select_keys.extend(["old_log_probs", "ref_log_probs", "advantages"])
        if "is_reference" in data.batch:
            select_keys.append("is_reference")
        non_tensor_select_keys = ["multi_modal_inputs"]

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.select(select_keys, non_tensor_select_keys).split(self.config.global_batch_size_per_device)

        metrics = defaultdict(list)
        for _ in range(self.config.ppo_epochs):
            if self.rank == 0:
                mini_batches = tqdm(mini_batches, desc="Train mini-batches", position=1)

            for mini_batch in mini_batches:
                total_response_tokens = torch.sum(mini_batch.batch["response_mask"])
                dist.all_reduce(total_response_tokens, op=dist.ReduceOp.SUM)
                total_sequences = torch.tensor(
                    len(mini_batch), dtype=torch.float32, device=total_response_tokens.device
                )
                dist.all_reduce(total_sequences, op=dist.ReduceOp.SUM)

                if self.config.dynamic_batching:
                    max_input_len = mini_batch.batch["input_ids"].size(-1)
                    max_token_len = self.config.micro_batch_size_per_device_for_update * max_input_len
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    if (
                        not self.config.padding_free
                        and self.config.loss_avg_mode in ("token", "seq")
                        and len(mini_batch) > self.config.micro_batch_size_per_device_for_update
                    ):
                        active_lens = mini_batch.batch["attention_mask"].sum(dim=1)
                        sort_idx = torch.argsort(active_lens, stable=True)
                        mini_batch = mini_batch.index_select(sort_idx)
                    micro_batches = mini_batch.split(self.config.micro_batch_size_per_device_for_update)

                if self.rank == 0:
                    micro_batches = tqdm(micro_batches, desc="Update policy", position=2)

                agg_device = total_response_tokens.device
                mb_agg: dict[str, list[torch.Tensor]] = {}

                def _acc_metric(key: str, num: torch.Tensor, den: torch.Tensor) -> None:
                    if key not in mb_agg:
                        mb_agg[key] = [
                            torch.zeros((), dtype=torch.float32, device=agg_device),
                            torch.zeros((), dtype=torch.float32, device=agg_device),
                        ]
                    mb_agg[key][0] += num.to(device=agg_device, dtype=torch.float32)
                    mb_agg[key][1] += den.to(device=agg_device, dtype=torch.float32)

                for micro_batch in micro_batches:
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_probs = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]
                    is_ref_mask = model_inputs.get("is_reference")

                    # all return: (bsz, response_length)
                    log_probs = self._forward_micro_batch(model_inputs, temperature=temperature)

                    pg_loss, pg_metrics = compute_policy_loss(
                        old_log_probs=old_log_probs,
                        log_probs=log_probs,
                        advantages=advantages,
                        response_mask=response_mask,
                        clip_ratio_low=self.config.clip_ratio_low,
                        clip_ratio_high=self.config.clip_ratio_high,
                        clip_ratio_dual=self.config.clip_ratio_dual,
                        loss_type=self.config.loss_type,
                        loss_avg_mode=self.config.loss_avg_mode,
                    )
                    # Split clipping diagnostics by advantage sign (consistent with loss_avg_mode)
                    with torch.no_grad():
                        ratio_diag = torch.exp(torch.clamp(log_probs - old_log_probs, -20.0, 20.0))
                        pos_upper = ((advantages > 0) & (ratio_diag > 1.0 + self.config.clip_ratio_high)).float()
                        neg_lower = ((advantages < 0) & (ratio_diag < 1.0 - self.config.clip_ratio_low)).float()
                        _acc_metric(
                            "actor/positive_upper_clipfrac",
                            *_weighted_metric_num_den(pos_upper, response_mask, self.config.loss_avg_mode),
                        )
                        _acc_metric(
                            "actor/negative_lower_clipfrac",
                            *_weighted_metric_num_den(neg_lower, response_mask, self.config.loss_avg_mode),
                        )
                        _acc_metric(
                            "actor/sampled_nll_proxy",
                            *_weighted_metric_num_den(-log_probs, response_mask, self.config.loss_avg_mode),
                        )
                        if is_ref_mask is not None:
                            ref_bool = is_ref_mask.to(device=log_probs.device, dtype=torch.bool)
                            _acc_metric(
                                "actor/reference_nll",
                                *_weighted_metric_num_den(
                                    -log_probs, response_mask, self.config.loss_avg_mode, seq_mask=ref_bool
                                ),
                            )

                    if self.config.use_kl_loss and "ref_log_probs" in model_inputs:
                        ref_log_probs = model_inputs["ref_log_probs"]
                        # compute kl loss
                        kld = compute_kl(
                            log_probs=log_probs,
                            ref_log_probs=ref_log_probs,
                            kl_penalty=self.config.kl_penalty,
                        )
                        kl_loss = average_loss(kld, response_mask, mode=self.config.loss_avg_mode)
                        loss = pg_loss + kl_loss * self.config.kl_coef
                        metrics["actor/kl_coef"] = self.config.kl_coef
                        with torch.no_grad():
                            _acc_metric(
                                "actor/kl_all",
                                *_weighted_metric_num_den(kld, response_mask, self.config.loss_avg_mode),
                            )
                            if is_ref_mask is not None:
                                ref_bool = is_ref_mask.to(device=kld.device, dtype=torch.bool)
                                _acc_metric(
                                    "actor/kl_reference",
                                    *_weighted_metric_num_den(
                                        kld, response_mask, self.config.loss_avg_mode, seq_mask=ref_bool
                                    ),
                                )
                                _acc_metric(
                                    "actor/kl_generated",
                                    *_weighted_metric_num_den(
                                        kld, response_mask, self.config.loss_avg_mode, seq_mask=~ref_bool
                                    ),
                                )
                    else:
                        loss = pg_loss

                    if self.config.reference_imitation_coef > 0 and "is_reference" in model_inputs:
                        imitation_loss = compute_reference_imitation_loss(
                            log_probs=log_probs,
                            response_mask=response_mask,
                            reference_mask=model_inputs["is_reference"],
                            loss_avg_mode=self.config.loss_avg_mode,
                        )
                        loss = loss + self.config.reference_imitation_coef * imitation_loss
                        append_to_dict(metrics, {"actor/reference_imitation_loss": imitation_loss.detach().item()})
                        metrics["actor/reference_imitation_coef"] = self.config.reference_imitation_coef

                    if self.config.loss_avg_mode == "seq":
                        loss = loss * response_mask.size(0) * self.world_size / total_sequences
                    else:
                        loss = loss * torch.sum(response_mask) * self.world_size / total_response_tokens
                    loss.backward()

                    batch_metrics = {f"actor/{k}": v for k, v in pg_metrics.items()}
                    batch_metrics["actor/pg_loss"] = pg_loss.detach().item()
                    append_to_dict(metrics, batch_metrics)

                # Globally aggregate mini-batch diagnostics across microbatches & ranks (fixes last-mb KL overwrite bug)
                reduced_diag: dict[str, float] = {}
                for k, (num_t, den_t) in mb_agg.items():
                    if dist.is_initialized():
                        dist.all_reduce(num_t, op=dist.ReduceOp.SUM)
                        dist.all_reduce(den_t, op=dist.ReduceOp.SUM)
                    if den_t.item() > 0:
                        val = (num_t / den_t).item()
                        reduced_diag[k] = val
                        if k == "actor/kl_all":
                            reduced_diag["actor/kl_loss"] = val
                if reduced_diag:
                    append_to_dict(metrics, reduced_diag)

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        return metrics
