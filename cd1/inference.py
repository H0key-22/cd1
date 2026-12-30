"""Interface to the inference engine (`cd1.nanovllm`): generation with decoding trajectories and weight sync."""
import glob
import json
import os
from typing import Any, Dict, Iterable, List, Tuple, Union

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from cd1.nanovllm import LLM, SamplingParams
from cd1.nanovllm.engine.sampler import Sampler
from cd1.nanovllm.engine.sequence import Sequence

ORDERS = Sampler.ORDERS
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_LORA_SUFFIXES = {".lora_A.weight": "A", ".lora_B.weight": "B"}


def make_engine(model: str, util: float, window: int = 16, max_model_len: int = 2048, max_num_seqs: int = 128,
                block: int = 256, batched: int = 8192, order: str = "contiguous") -> LLM:
    """Build the inference engine on the current GPU.

    Args:
        model: Model directory.
        util: Fraction of GPU memory the engine may use.
        window: Sliding-window size of the decoder.
        max_model_len: Maximum sequence length.
        max_num_seqs: Maximum number of sequences decoded together.
        block: KV-cache block size in tokens.
        batched: Maximum number of tokens per prefill batch.
        order: Decoding order, one of `ORDERS`.
    """
    llm = LLM(model=model, tensor_parallel_size=1, window_size=window, max_model_len=max_model_len,
              gpu_memory_utilization=util, max_num_seqs=max_num_seqs, kvcache_block_size=block,
              max_num_batched_tokens=batched, enforce_eager=False)
    set_order(llm, order)
    return llm


def set_order(llm: LLM, order: str) -> None:
    assert order in ORDERS, order
    llm.model_runner.sampler.order = order


def sampling_params(temperature: float, max_tokens: int, threshold: float, stop: Iterable[str]) -> SamplingParams:
    return SamplingParams(temperature=temperature, max_tokens=max_tokens, entropy_threshold=threshold,
                          pos_penalty_factor=0.0, stop=list(stop))


def generate(llm: LLM, prompts: List[Union[str, List[int]]], params: SamplingParams,
             log: bool = True) -> List[Dict[str, Any]]:
    """Decode a batch of prompts.

    Args:
        llm: Engine from `make_engine`.
        prompts: Prompt strings or token-id lists.
        params: Sampling parameters.
        log: Whether to record the decoding trajectory.

    Returns:
        One dict per prompt with `prompt_ids`, `resp_ids`, `text` and `finish` ("length" or "stop"). With `log`
        it also has:

        - commit: Per response token, the number of response tokens committed before its forward pass.
        - logp: Per response token, its sampling log-prob.
        - forwards: Number of forward passes.
        - ok: Whether the trajectory is complete.

        Decode totals of the call are stored in `generate.last_stats`.
    """
    decoder = llm.model_runner.decoder
    decoder.fill_records.clear()
    decoder.record_fills = log
    decoder.record_temperature = params.temperature
    prompts = [llm.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt) for prompt in prompts]
    # Sequence ids are consecutive from here, in prompt order.
    first_seq_id = next(Sequence.counter) + 1
    try:
        outputs = llm.generate(prompts, params, use_tqdm=False)
    finally:
        decoder.record_fills = False
    stats = outputs[0].get("stats", {}) if outputs else {}
    generate.last_stats = {"decode_tokens": stats.get("decode_tokens", 0),
                           "decode_forwards": stats.get("decode_forwards", 0)}
    rollouts = []
    for idx, (prompt_ids, output) in enumerate(zip(prompts, outputs)):
        rollout = {"prompt_ids": prompt_ids, "resp_ids": list(output["token_ids"]), "text": output["text"]}
        rollout["finish"] = "length" if len(rollout["resp_ids"]) >= params.max_tokens else "stop"
        if log:
            rollout.update(_trajectory(decoder.fill_records.get(first_seq_id + idx, []), rollout))
        rollouts.append(rollout)
    return rollouts


def _trajectory(records: List[Tuple[int, int, int, float]], rollout: Dict[str, Any]) -> Dict[str, Any]:
    prompt_len = len(rollout["prompt_ids"])
    resp_len = len(rollout["resp_ids"])
    commit = [-1] * resp_len
    logp = [0.0] * resp_len
    tokens = [-1] * resp_len
    forwards = set()
    # Later records overwrite earlier ones (preemption resets the window). Fills past the response are dropped.
    for commit_abs, pos_abs, token, token_logp in records:
        resp_idx = pos_abs - prompt_len
        if 0 <= resp_idx < resp_len:
            commit[resp_idx] = commit_abs - prompt_len
            logp[resp_idx] = token_logp
            tokens[resp_idx] = token
            forwards.add(commit_abs)
    ok = all(boundary >= 0 for boundary in commit) and tokens == rollout["resp_ids"]
    return {"commit": commit, "logp": logp, "forwards": len(forwards), "ok": ok}


def _copy_weight(param: torch.nn.Parameter, weight: torch.Tensor) -> None:
    param.data.copy_(weight)


@torch.no_grad()
def push_weights(llm: LLM, named: Iterable[Tuple[str, torch.Tensor]]) -> None:
    """Copy weights (HF parameter names) into the engine in place and clear the prefix cache."""
    model = llm.model_runner.model
    for name, weight in named:
        weight = weight.to("cuda", torch.bfloat16)
        for hf_key, (packed_key, shard_id) in model.packed_modules_mapping.items():
            if hf_key in name:
                param = model.get_parameter(name.replace(hf_key, packed_key))
                param.weight_loader(param, weight, shard_id)
                break
        else:
            param = model.get_parameter(name)
            getattr(param, "weight_loader", _copy_weight)(param, weight)
    clear_prefix_cache(llm)
    torch.cuda.synchronize()


def clear_prefix_cache(llm: LLM) -> None:
    block_manager = llm.scheduler.block_manager
    block_manager.hash_to_block_id.clear()
    for block in block_manager.blocks:
        block.hash, block.token_ids = -1, []


def load_lora_into_engine(llm: LLM, model_dir: str, adapter_dir: str) -> int:
    """Merge a peft LoRA adapter into the engine weights.

    Returns:
        The number of merged tensors.
    """
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        lora_config = json.load(f)
    scale = lora_config["lora_alpha"] / lora_config["r"]
    lora_pairs = {}
    for key, tensor in load_file(os.path.join(adapter_dir, "adapter_model.safetensors")).items():
        hf_key = key.replace("base_model.model.", "")
        for suffix, factor in _LORA_SUFFIXES.items():
            if hf_key.endswith(suffix):
                lora_pairs.setdefault(hf_key[:-len(suffix)] + ".weight", {})[factor] = tensor
    num_merged = 0
    for shard_path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(shard_path, "pt", device="cpu") as shard:
            for name in shard.keys():
                if name in lora_pairs:
                    lora_a = lora_pairs[name]["A"].cuda().float()
                    lora_b = lora_pairs[name]["B"].cuda().float()
                    merged = shard.get_tensor(name).cuda().float()
                    merged += scale * (lora_b @ lora_a)
                    push_weights(llm, [(name, merged.to(torch.bfloat16))])
                    num_merged += 1
    assert num_merged == len(lora_pairs), (num_merged, len(lora_pairs))
    return num_merged


@torch.no_grad()
def restore_base_weights(llm: LLM, model_dir: str) -> int:
    """Reload the base weights of every LoRA target module, undoing a merged adapter."""
    named = []
    for shard_path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(shard_path, "pt", device="cpu") as shard:
            for name in shard.keys():
                if any(f".{target}.weight" in name for target in LORA_TARGET_MODULES):
                    named.append((name, shard.get_tensor(name)))
    push_weights(llm, named)
    return len(named)
