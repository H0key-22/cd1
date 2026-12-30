"""Exact likelihood of a contiguous decoding trajectory in one forward pass.

A rollout with prompt length P and response length R becomes a sequence of length P + 2R:

    [prompt | response]  causal memory, position ids 0 .. P+R-1
    [R x MASK]           prediction rows, position ids P .. P+R-1

The prediction row of token j attends to the memory before the commit boundary of its decoding step and to the
prediction rows from that boundary up to itself, which is what position j saw when it was decoded.
"""
from typing import Any, Dict, List

import torch

MASK_ID = 151665
PAD_ID = 151643
SEQ_LEN_MULTIPLE = 8


def build_batch(samples: List[Dict[str, Any]], device: str, pad_id: int = PAD_ID) -> Dict[str, torch.Tensor]:
    """Build the inputs of the likelihood forward pass.

    Args:
        samples: Rollouts with `prompt_ids`, `resp_ids` and `commit` (see `cd1.inference.generate`).
        device: Target device of the returned tensors.
        pad_id: Padding token id.

    Returns:
        input_ids [B, S], position_ids [B, S], mask [B, 1, S, S] (True = visible), pred_idx [B, R] (row of each
        prediction), tgt [B, R] and valid [B, R].
    """
    batch_size = len(samples)
    seq_lens = [len(sample["prompt_ids"]) + 2 * len(sample["resp_ids"]) for sample in samples]
    seq_len = max(seq_lens)
    seq_len = (seq_len + SEQ_LEN_MULTIPLE - 1) // SEQ_LEN_MULTIPLE * SEQ_LEN_MULTIPLE
    input_ids = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
    position_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
    mask = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=torch.bool)
    max_resp_len = max(len(sample["resp_ids"]) for sample in samples)
    pred_idx = torch.zeros((batch_size, max_resp_len), dtype=torch.long)
    targets = torch.zeros((batch_size, max_resp_len), dtype=torch.long)
    valid = torch.zeros((batch_size, max_resp_len), dtype=torch.bool)
    key_pos = torch.arange(seq_len)
    for row, sample in enumerate(samples):
        prompt_len = len(sample["prompt_ids"])
        resp_len = len(sample["resp_ids"])
        mem_len = prompt_len + resp_len

        input_ids[row, :prompt_len] = torch.tensor(sample["prompt_ids"])
        input_ids[row, prompt_len:mem_len] = torch.tensor(sample["resp_ids"])
        input_ids[row, mem_len:mem_len + resp_len] = MASK_ID
        position_ids[row, :mem_len] = torch.arange(mem_len)
        position_ids[row, mem_len:mem_len + resp_len] = torch.arange(prompt_len, mem_len)
        mask[row, 0, :mem_len, :mem_len] = torch.tril(torch.ones(mem_len, mem_len, dtype=torch.bool))

        commit = torch.tensor(sample["commit"], dtype=torch.long)
        resp_pos = torch.arange(resp_len)
        pred_rows = mem_len + resp_pos
        mask[row, 0, pred_rows, :] = (key_pos[None, :] < (prompt_len + commit)[:, None])
        same_pass_first = mem_len + commit
        same_pass_last = mem_len + resp_pos
        in_same_pass = (key_pos[None, :] >= same_pass_first[:, None]) & (key_pos[None, :] <= same_pass_last[:, None])
        mask[row, 0, pred_rows, :] |= in_same_pass

        if seq_len > mem_len + resp_len:
            # Padding rows attend to themselves to avoid NaN.
            pad_rows = torch.arange(mem_len + resp_len, seq_len)
            mask[row, 0, pad_rows, pad_rows] = True
        pred_idx[row, :resp_len] = pred_rows
        targets[row, :resp_len] = torch.tensor(sample["resp_ids"])
        valid[row, :resp_len] = True
    tensors = dict(input_ids=input_ids, position_ids=position_ids, mask=mask, pred_idx=pred_idx, tgt=targets,
                   valid=valid)
    return {name: tensor.to(device, non_blocking=True) for name, tensor in tensors.items()}


def token_logps(model, batch: Dict[str, torch.Tensor], temperature: float = 1.0, chunk: int = 1024) -> torch.Tensor:
    """Compute the log-prob of every response token.

    Args:
        model: The HF model, optionally wrapped by peft.
        batch: Output of `build_batch`.
        temperature: Temperature the rollouts were sampled at.
        chunk: Number of rows per lm_head call.

    Returns:
        Log-probs of shape [B, R], zero at padded positions.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    out = base.model(input_ids=batch["input_ids"], position_ids=batch["position_ids"],
                     attention_mask={"full_attention": batch["mask"]}, use_cache=False)
    hidden = out.last_hidden_state
    batch_size, num_pred = batch["pred_idx"].shape
    gather_idx = batch["pred_idx"][..., None].expand(batch_size, num_pred, hidden.shape[-1])
    pred_hidden = hidden.gather(1, gather_idx).reshape(batch_size * num_pred, -1)
    targets = batch["tgt"].reshape(-1)
    logp_chunks = []
    for start in range(0, pred_hidden.shape[0], chunk):
        logits = base.lm_head(pred_hidden[start:start + chunk]).float()
        if temperature != 1.0:
            logits = logits / temperature
        chunk_targets = targets[start:start + chunk, None]
        chunk_logp = torch.log_softmax(logits, -1)
        logp_chunks.append(chunk_logp.gather(-1, chunk_targets)[:, 0])
    return torch.cat(logp_chunks).reshape(batch_size, num_pred) * batch["valid"]
