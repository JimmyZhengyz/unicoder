import types
import torch
import torch.nn as nn
import torch.nn.functional as F

from verl.protocol import DataProto
from verl.workers.actor.config import ActorConfig
from verl.workers.actor.dp_actor import DataParallelPPOActor, _try_left_align_for_sdpa


class _ToyCausalLM(nn.Module):
    """Causal transformer block with RoPE-like position embedding & multimodal scatter."""

    def __init__(self, vocab_size: int = 64, hidden: int = 32, image_token_id: int = 63):
        super().__init__()
        self.image_token_id = image_token_id
        self.emb = nn.Embedding(vocab_size, hidden)
        self.pos_proj = nn.Linear(3, hidden, bias=False)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.saw_none_mask = 0
        self.saw_seqlen = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        pixel_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
        logits_to_keep: int = 0,
    ):
        bsz, seqlen = input_ids.shape
        self.saw_seqlen.append(seqlen)
        if attention_mask is None:
            self.saw_none_mask += 1
        x = self.emb(input_ids)
        if pixel_embeds is not None:
            img_mask = (input_ids == self.image_token_id).unsqueeze(-1).expand_as(x)
            x = x.masked_scatter(img_mask, pixel_embeds.to(x.dtype))
        if position_ids is not None:
            if position_ids.dim() == 3:
                # (4, bsz, seqlen) -> use mRoPE channels [1:]
                pos_feat = position_ids[1:].float().permute(1, 2, 0) / 100.0
            else:
                pos_feat = position_ids.float().unsqueeze(-1).expand(-1, -1, 3) / 100.0
            x = x + self.pos_proj(pos_feat)

        q = self.q(x).unsqueeze(1)  # (B, 1, L, H)
        k = self.k(x).unsqueeze(1)
        v = self.v(x).unsqueeze(1)
        if attention_mask is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        else:
            causal = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool, device=input_ids.device))
            key_ok = attention_mask.bool()[:, None, None, :]
            mask = causal[None, None, :, :] & key_ok
            # Avoid all-False rows for leading pad tokens
            has_any = mask.any(dim=-1, keepdim=True)
            mask = torch.where(has_any, mask, torch.eye(seqlen, dtype=torch.bool, device=input_ids.device)[None, None])
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        h = x + self.o(attn_out.squeeze(1))
        if logits_to_keep and logits_to_keep < seqlen:
            h = h[:, -logits_to_keep:, :]
        return types.SimpleNamespace(logits=self.lm_head(h))


def _make_batch(seed: int = 0, bsz: int = 6, prompt_len: int = 40, resp_len: int = 32):
    g = torch.Generator().manual_seed(seed)
    seqlen = prompt_len + resp_len
    input_ids = torch.zeros((bsz, seqlen), dtype=torch.long)
    attention_mask = torch.zeros((bsz, seqlen), dtype=torch.long)
    position_ids = torch.zeros((bsz, 4, seqlen), dtype=torch.long)
    responses = torch.zeros((bsz, resp_len), dtype=torch.long)
    mm_list = []

    p_lens = [5, 19, 8, 30, 12, 6][:bsz]
    r_lens = [10, 0, 24, 5, 18, 1][:bsz]
    for i, (p_i, r_i) in enumerate(zip(p_lens, r_lens)):
        p_toks = torch.randint(1, 60, (p_i,), generator=g)
        # Put 2 image placeholder tokens inside prompt
        if p_i >= 4:
            p_toks[1] = 63
            p_toks[2] = 63
            mm_list.append({"pixel_embeds": torch.randn((2, 32), generator=g)})
        else:
            mm_list.append({"pixel_embeds": torch.randn((0, 32), generator=g)})
        r_toks = torch.randint(1, 60, (r_i,), generator=g)
        src_s = prompt_len - p_i
        input_ids[i, src_s:prompt_len] = p_toks
        input_ids[i, prompt_len : prompt_len + r_i] = r_toks
        responses[i, :r_i] = r_toks
        attention_mask[i, src_s : prompt_len + r_i] = 1
        t_i = p_i + r_i
        # Channel 0 = text_position_ids (0..t_i-1), channels 1..3 = synthetic mRoPE
        position_ids[i, 0, src_s : prompt_len + r_i] = torch.arange(t_i)
        position_ids[i, 1, src_s : prompt_len + r_i] = torch.arange(t_i) // 2
        position_ids[i, 2, src_s : prompt_len + r_i] = torch.arange(t_i) % 3
        position_ids[i, 3, src_s : prompt_len + r_i] = torch.arange(t_i) % 5

    return DataProto.from_dict(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": responses,
            "response_mask": attention_mask[:, prompt_len:],
        },
        non_tensors={"multi_modal_inputs": mm_list},
        meta_info={"temperature": 0.7},
    )


def test_left_align_sdpa_exact_numerical_and_gradient_equivalence():
    torch.manual_seed(42)
    model_fast = _ToyCausalLM()
    model_ref = _ToyCausalLM()
    model_ref.load_state_dict(model_fast.state_dict())

    cfg = ActorConfig(
        padding_free=False,
        dynamic_batching=False,
        use_torch_compile=False,
        micro_batch_size_per_device_for_experience=2,
        micro_batch_size_per_device_for_update=2,
    )
    actor_fast = DataParallelPPOActor(config=cfg, actor_module=model_fast)
    batch = _make_batch(seed=7, bsz=6, prompt_len=40, resp_len=32)

    # Compute fast (left-aligned + length-sorted + attention_mask=None)
    lp_fast = actor_fast.compute_log_prob(batch)
    assert model_fast.saw_none_mask == 3, "Expected attention_mask=None on all 3 microbatches"
    assert max(model_fast.saw_seqlen) < 72, "Expected trimmed seqlen strictly smaller than 72"

    # Compute reference directly with padded SDPA (original path)
    with torch.no_grad():
        mm = {"pixel_embeds": torch.cat([x["pixel_embeds"] for x in batch.non_tensor_batch["multi_modal_inputs"]], dim=0)}
        out_ref = model_ref(
            input_ids=batch.batch["input_ids"],
            attention_mask=batch.batch["attention_mask"],
            position_ids=batch.batch["position_ids"].transpose(0, 1),
            **mm,
            logits_to_keep=33,
        )
        logits_ref = out_ref.logits / 0.7
        logits_ref = logits_ref[:, :-1, :]
        lp_ref = actor_fast.log_probs_from_logits(logits_ref, batch.batch["responses"])

    resp_mask = batch.batch["response_mask"].bool()
    max_diff = (lp_fast[resp_mask] - lp_ref[resp_mask]).abs().max().item()
    assert max_diff < 1e-5, f"Active log_prob mismatch: {max_diff}"
    # Right-padded response positions must be exactly zero
    assert (lp_fast[~resp_mask] == 0.0).all()

    # Verify exact gradient equivalence on active response positions
    model_fast.zero_grad()
    model_ref.zero_grad()
    mb = {**batch.batch, **batch.non_tensor_batch}
    lp_fast_grad = actor_fast._forward_micro_batch(mb, temperature=0.7)
    loss_fast = (lp_fast_grad * batch.batch["response_mask"]).sum()
    loss_fast.backward()

    mm = {"pixel_embeds": torch.cat([x["pixel_embeds"] for x in batch.non_tensor_batch["multi_modal_inputs"]], dim=0)}
    out_ref = model_ref(
        input_ids=batch.batch["input_ids"],
        attention_mask=batch.batch["attention_mask"],
        position_ids=batch.batch["position_ids"].transpose(0, 1),
        **mm,
        logits_to_keep=33,
    )
    lp_ref_grad = actor_fast.log_probs_from_logits((out_ref.logits / 0.7)[:, :-1, :], batch.batch["responses"])
    loss_ref = (lp_ref_grad * batch.batch["response_mask"]).sum()
    loss_ref.backward()

    for (n1, p1), (n2, p2) in zip(model_fast.named_parameters(), model_ref.named_parameters()):
        assert n1 == n2
        grad_diff = (p1.grad - p2.grad).abs().max().item()
        assert grad_diff < 1e-4, f"Gradient mismatch on {n1}: {grad_diff}"


def test_left_align_falls_back_on_non_contiguous_mask():
    input_ids = torch.ones((2, 10), dtype=torch.long)
    # Non-contiguous hole in prompt mask
    attention_mask = torch.tensor(
        [
            [1, 0, 1, 1, 1, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    position_ids = torch.arange(10).unsqueeze(0).expand(2, 10)
    assert _try_left_align_for_sdpa(input_ids, attention_mask, position_ids, response_length=5) is None


def test_seq_mode_microbatch_scaling_invariance():
    from verl.trainer.core_algos import average_loss

    # 4 sequences with wildly unequal active response lengths (like 350-tok SVG ref vs 4096-tok loop)
    vals = torch.tensor(
        [
            [2.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [6.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 5.0, 7.0, 9.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
        ],
        dtype=torch.float32,
    )
    full_seq_loss = average_loss(vals, mask, mode="seq")
    # Length-sorted split into 2 microbatches of size 2: (idx 2, 0) and (idx 3, 1)
    mb1 = average_loss(vals[[2, 0]], mask[[2, 0]], mode="seq") * (2.0 / 4.0)
    mb2 = average_loss(vals[[3, 1]], mask[[3, 1]], mode="seq") * (2.0 / 4.0)
    assert torch.allclose(full_seq_loss, mb1 + mb2, atol=1e-6)


def test_weighted_metric_num_den_global_kl_and_ref_split():
    from verl.workers.actor.dp_actor import _weighted_metric_num_den

    kld = torch.tensor(
        [
            [0.2, 0.4, 0.0, 0.0],  # ref seq (mean=0.3, sum=0.6, len=2)
            [1.0, 1.0, 1.0, 1.0],  # gen seq (mean=1.0, sum=4.0, len=4)
            [0.6, 0.0, 0.0, 0.0],  # ref seq (mean=0.6, sum=0.6, len=1)
            [2.0, 4.0, 0.0, 0.0],  # gen seq (mean=3.0, sum=6.0, len=2)
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor(
        [
            [1, 1, 0, 0],
            [1, 1, 1, 1],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
        ],
        dtype=torch.float32,
    )
    is_ref = torch.tensor([True, False, True, False])

    # Split across two microbatches (indices [0, 1] and [2, 3]) and verify exact global seq & token aggregation
    for mode, exp_all, exp_ref, exp_gen in [
        ("seq", (0.3 + 1.0 + 0.6 + 3.0) / 4.0, (0.3 + 0.6) / 2.0, (1.0 + 3.0) / 2.0),
        ("token", (0.6 + 4.0 + 0.6 + 6.0) / 9.0, (0.6 + 0.6) / 3.0, (4.0 + 6.0) / 6.0),
    ]:
        n1, d1 = _weighted_metric_num_den(kld[:2], mask[:2], mode)
        n2, d2 = _weighted_metric_num_den(kld[2:], mask[2:], mode)
        assert abs(((n1 + n2) / (d1 + d2)).item() - exp_all) < 1e-6

        nr1, dr1 = _weighted_metric_num_den(kld[:2], mask[:2], mode, seq_mask=is_ref[:2])
        nr2, dr2 = _weighted_metric_num_den(kld[2:], mask[2:], mode, seq_mask=is_ref[2:])
        assert abs(((nr1 + nr2) / (dr1 + dr2)).item() - exp_ref) < 1e-6

        ng1, dg1 = _weighted_metric_num_den(kld[:2], mask[:2], mode, seq_mask=~is_ref[:2])
        ng2, dg2 = _weighted_metric_num_den(kld[2:], mask[2:], mode, seq_mask=~is_ref[2:])
        assert abs(((ng1 + ng2) / (dg1 + dg2)).item() - exp_gen) < 1e-6


