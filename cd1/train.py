"""ELPO training of a WeDLM model with contiguous parallel decoding.

Usage:
    torchrun --nproc_per_node gpu -m cd1.train config=configs/train/7b_math.yaml [section.key=value ...]

Each process holds the inference engine for rollouts and the HF model with a LoRA adapter for the policy update.
"""
import json
import os
import random
import time
from typing import Any, Dict, List

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf

from cd1 import inference, tasks
from cd1.config import get_config
from cd1.likelihood import build_batch, token_logps

STD_EPS = 1e-6
ADV_EPS = 1e-8
EVAL_CHUNK = 16
EVAL_TEMPERATURE = 0.0
LOG_RATIO_CLAMP = 10
ENGINE_MAX_MODEL_LEN = 5120
ADAM_BETAS = (0.9, 0.99)
PROCESS_START = time.time()


def allreduce_sum(values: List[float]) -> List[float]:
    totals = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(totals)
    return totals.tolist()


def pad_stack(micro_batch, key, length):
    padded = [torch.nn.functional.pad(sample[key], (0, length - len(sample[key]))) for sample in micro_batch]
    return torch.stack(padded).cuda()


def fast_attention():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION])


def group_advantages(rewards: List[float], group_size: int) -> List[float]:
    """Standardize rewards within each group of rollouts of the same prompt."""
    advantages = []
    for group_start in range(0, len(rewards), group_size):
        reward = torch.tensor(rewards[group_start:group_start + group_size])
        if reward.std() > 0:
            advantage = (reward - reward.mean()) / (reward.std(unbiased=False) + STD_EPS)
        else:
            advantage = torch.zeros(group_size)
        advantages += advantage.tolist()
    return advantages


class ElpoTrainer:

    def __init__(self, config: DictConfig):
        self.config = config
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.out_dir = config.experiment.output_dir
        self.task = tasks.TRAIN_TASKS[config.dataset.task]
        self._build_engine()
        self._build_policy()
        self._build_data()
        self.best_acc = -1.0
        self.start_tpf = None

    def log(self, *values):
        if self.rank == 0:
            print(*values, flush=True)

    def append_jsonl(self, file_name, record):
        if self.rank == 0:
            with open(os.path.join(self.out_dir, file_name), "a") as log_file:
                log_file.write(json.dumps(record) + "\n")

    def _build_engine(self):
        config = self.config
        rollout = config.rollout
        self.llm = inference.make_engine(config.model.path, util=rollout.engine_memory_fraction,
                                        window=rollout.window_size, max_model_len=ENGINE_MAX_MODEL_LEN)
        self.train_sampling = inference.sampling_params(rollout.temperature, rollout.max_new_tokens,
                                                       rollout.entropy_threshold, tasks.STOP)
        self.eval_sampling = inference.sampling_params(EVAL_TEMPERATURE, rollout.max_new_tokens,
                                                      rollout.entropy_threshold, tasks.STOP)

    def _build_policy(self):
        config = self.config
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        hf_model = AutoModelForCausalLM.from_pretrained(config.model.path, trust_remote_code=True,
                                                        torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
        hf_model.config.use_cache = False
        lora_config = LoraConfig(r=config.model.lora_rank, lora_alpha=config.model.lora_alpha, lora_dropout=0.0,
                                 target_modules=list(inference.LORA_TARGET_MODULES))
        self.model = get_peft_model(hf_model, lora_config)
        if config.model.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
        self.params = [param for param in self.model.parameters() if param.requires_grad]
        # LoRA weights are trained in fp32. Gradients are preallocated for the all-reduce.
        for param in self.params:
            param.data = param.data.float()
            param.grad = torch.zeros_like(param.data)
        with torch.no_grad():
            for param in self.params:
                dist.broadcast(param.data, src=0)
        self.optimizer = torch.optim.AdamW(self.params, lr=config.training.learning_rate, betas=ADAM_BETAS,
                                           weight_decay=config.training.weight_decay)
        self.lora_modules = [(name.replace("base_model.model.", "") + ".weight", module)
                             for name, module in self.model.named_modules()
                             if hasattr(module, "lora_A") and "default" in module.lora_A]
        num_trainable_m = sum(param.numel() for param in self.params) / 1e6
        free_gb = torch.cuda.mem_get_info()[0] / 2**30
        self.log(f"[init] trainable {num_trainable_m:.1f}M, free GB {free_gb:.1f}, "
                 f"wall s {time.time() - PROCESS_START:.0f}")

    def _build_data(self):
        config = self.config
        tasks.set_prompt_model(config.model.path)
        train_items, eval_items = self.task["items"]()
        random.Random(config.experiment.seed).shuffle(train_items)
        self.train_items = train_items
        self.eval_items = eval_items
        self.log(f"[data] task {config.dataset.task}: train {len(self.train_items)}, eval {len(self.eval_items)}")

    @torch.no_grad()
    def push_policy_to_engine(self) -> None:
        """Merge the LoRA weights and copy them into the engine."""
        named = []
        for name, module in self.lora_modules:
            lora_delta = module.lora_B["default"].weight.float() @ module.lora_A["default"].weight.float()
            merged = module.base_layer.weight.float() + module.scaling["default"] * lora_delta
            named.append((name, merged.to(torch.bfloat16)))
        inference.push_weights(self.llm, named)

    def evaluate(self, step: int) -> Dict[str, Any]:
        config = self.config
        eval_start = time.time()
        my_items = self.eval_items[self.rank::self.world]
        num_correct = 0.0
        decode_tokens = decode_forwards = 0
        total_len = total_answer_len = total_forwards_to_answer = num_hit_max = 0
        for start in range(0, len(my_items), EVAL_CHUNK):
            chunk = my_items[start:start + EVAL_CHUNK]
            rollouts = inference.generate(self.llm, [item["prompt"] for item in chunk], self.eval_sampling, log=True)
            texts = [rollout["text"] for rollout in rollouts]
            num_correct += sum(self.task["correct"](texts, [item["answer"] for item in chunk]))
            decode_tokens += inference.generate.last_stats["decode_tokens"]
            decode_forwards += inference.generate.last_stats["decode_forwards"]
            for rollout in rollouts:
                answer_len, forwards_to_answer = tasks.answer_stats(self.llm.tokenizer, config.dataset.task, rollout)
                total_len += len(rollout["resp_ids"])
                total_answer_len += answer_len
                total_forwards_to_answer += forwards_to_answer
                num_hit_max += rollout["finish"] == "length"
        (num_correct, decode_tokens, decode_forwards, num_items, total_len, total_answer_len,
         total_forwards_to_answer, num_hit_max) = allreduce_sum(
            [num_correct, decode_tokens, decode_forwards, len(my_items), total_len, total_answer_len,
             total_forwards_to_answer, num_hit_max])
        result = {"step": step, "eval_acc": num_correct / num_items,
                  "eval_tok_per_fwd": decode_tokens / max(1, decode_forwards), "eval_n": int(num_items),
                  "eval_tpf_to_answer": total_answer_len / max(1, total_forwards_to_answer),
                  "eval_len": total_len / num_items, "eval_len_to_answer": total_answer_len / num_items,
                  "eval_hit_max": num_hit_max / num_items, "t_eval": round(time.time() - eval_start, 1),
                  "wall_s": round(time.time() - PROCESS_START, 1)}
        self.log("[eval]", json.dumps(result))
        self.append_jsonl("eval_log.jsonl", result)
        return result

    def save_checkpoint(self, name, result):
        if self.rank == 0:
            ckpt_dir = os.path.join(self.out_dir, name)
            self.model.save_pretrained(ckpt_dir)
            with open(os.path.join(ckpt_dir, "eval.json"), "w") as result_file:
                json.dump(result, result_file)

    def update_checkpoint(self, result: Dict[str, Any]) -> None:
        """Save `ckpt_best` on a new best accuracy among the evals that keep the tokens per forward."""
        if self.start_tpf is None:
            self.start_tpf = result["eval_tpf_to_answer"]
        min_tpf = self.config.evaluation.min_tpf_ratio * self.start_tpf
        if result["eval_tpf_to_answer"] < min_tpf or result["eval_acc"] <= self.best_acc:
            return
        self.best_acc = result["eval_acc"]
        self.save_checkpoint("ckpt_best", result)

    def collect_rollouts(self, step: int):
        config = self.config
        prompts_per_gpu = config.rollout.prompts_per_gpu
        group_size = config.rollout.group_size
        rollout_start = time.time()
        first_item = (step - 1) * prompts_per_gpu * self.world + self.rank * prompts_per_gpu
        items = [self.train_items[(first_item + offset) % len(self.train_items)] for offset in range(prompts_per_gpu)]
        prompts = [item["prompt"] for item in items for _ in range(group_size)]
        rollouts = inference.generate(self.llm, prompts, self.train_sampling, log=True)
        decode_stats = dict(inference.generate.last_stats)
        reward_start = time.time()
        answers = [item["answer"] for item in items for _ in range(group_size)]
        rewards = self.task["reward"]([rollout["text"] for rollout in rollouts], answers)
        timing = {"t_roll": reward_start - rollout_start, "t_reward": time.time() - reward_start}
        return rollouts, rewards, decode_stats, timing

    @torch.no_grad()
    def reference_logps(self, samples: List[Dict[str, Any]]) -> None:
        """Attach the log-probs of the frozen base model (and of the current policy if it is updated more than once)."""
        config = self.config
        micro = config.training.micro_batch_size
        with fast_attention():
            for start in range(0, len(samples), micro):
                micro_batch = samples[start:start + micro]
                batch = build_batch(micro_batch, "cuda")
                old_logp = None
                if config.training.updates_per_step > 1:
                    old_logp = token_logps(self.model, batch, config.rollout.temperature)
                with self.model.disable_adapter():
                    ref_logp = token_logps(self.model, batch, config.rollout.temperature)
                for row, sample in enumerate(micro_batch):
                    num_valid = int(batch["valid"][row].sum())
                    if old_logp is not None:
                        sample["old"] = old_logp[row, :num_valid].cpu()
                    sample["ref"] = ref_logp[row, :num_valid].cpu()
                    sample["engine_logp"] = torch.tensor(sample["logp"][:num_valid], dtype=torch.float)

    def update_policy(self, samples: List[Dict[str, Any]]) -> Dict[str, float]:
        config = self.config
        training = config.training
        num_updates = training.updates_per_step
        single_update = num_updates == 1
        stats = {"loss": 0.0, "kl": 0.0, "clipfrac": 0.0, "ratio": 0.0, "tok": 0.0, "gnorm": 0.0, "engine_dlogp": 0.0}
        self.model.train()
        for update_idx in range(num_updates):
            update_samples = samples[update_idx::num_updates]
            num_tokens_local = sum(len(sample["resp_ids"]) for sample in update_samples)
            num_tokens = max(1.0, allreduce_sum([num_tokens_local])[0])
            self.optimizer.zero_grad(set_to_none=False)
            for start in range(0, len(update_samples), training.micro_batch_size):
                micro_batch = update_samples[start:start + training.micro_batch_size]
                batch = build_batch(micro_batch, "cuda")
                with fast_attention():
                    logp = token_logps(self.model, batch, config.rollout.temperature)
                max_len = logp.shape[1]
                old_logp = logp.detach() if single_update else pad_stack(micro_batch, "old", max_len)
                ref_logp = pad_stack(micro_batch, "ref", max_len)
                engine_logp = pad_stack(micro_batch, "engine_logp", max_len)
                valid = batch["valid"].float()
                advantage = torch.tensor([sample["adv"] for sample in micro_batch], device="cuda")[:, None]
                ratio = torch.exp(torch.clamp(logp - old_logp, -LOG_RATIO_CLAMP, LOG_RATIO_CLAMP))
                clipped_ratio = torch.clamp(ratio, 1 - training.clip_range, 1 + training.clip_range)
                policy_loss = -torch.min(ratio * advantage, clipped_ratio * advantage)
                # k3 estimator of KL(policy || reference).
                ref_log_ratio = ref_logp - logp
                kl_term = torch.exp(ref_log_ratio) - ref_log_ratio - 1
                loss_per_token = policy_loss + training.kl_coef * kl_term
                loss = (loss_per_token * valid).sum() / num_tokens
                with fast_attention():
                    loss.backward()
                with torch.no_grad():
                    is_clipped = (ratio < 1 - training.clip_range) | (ratio > 1 + training.clip_range)
                    stats["loss"] += float((loss_per_token * valid).sum())
                    stats["kl"] += float((kl_term * valid).sum())
                    stats["clipfrac"] += float((is_clipped.float() * valid).sum())
                    stats["ratio"] += float((ratio * valid).sum())
                    stats["tok"] += float(valid.sum())
                    stats["engine_dlogp"] += float(((old_logp - engine_logp) * valid).abs().sum())
            flat_grads = torch.cat([param.grad.reshape(-1) for param in self.params])
            dist.all_reduce(flat_grads)
            offset = 0
            for param in self.params:
                numel = param.numel()
                param.grad.copy_(flat_grads[offset:offset + numel].view_as(param))
                offset += numel
            grad_norm = torch.nn.utils.clip_grad_norm_(self.params, config.training.max_grad_norm)
            stats["gnorm"] += float(grad_norm) / num_updates
            self.optimizer.step()
        self.model.eval()
        return stats

    def train_step(self, step):
        config = self.config
        step_start = time.time()
        self.model.eval()
        rollouts, rewards, decode_stats, timing = self.collect_rollouts(step)
        advantages = group_advantages(rewards, config.rollout.group_size)
        samples = []
        num_bad_records = 0
        for rollout, advantage in zip(rollouts, advantages):
            # Groups with identical rewards have zero advantage and are skipped.
            if not rollout["ok"]:
                num_bad_records += 1
            elif abs(advantage) > ADV_EPS:
                samples.append(dict(rollout, adv=advantage))
        random.Random(config.experiment.seed * 1000 + step).shuffle(samples)
        self.reference_logps(samples)
        stats = self.update_policy(samples)
        self.push_policy_to_engine()

        total_resp_len = sum(len(rollout["resp_ids"]) for rollout in rollouts)
        num_truncated = sum(rollout["finish"] == "length" for rollout in rollouts)
        (loss_sum, kl_sum, clipfrac_sum, ratio_sum, tok_sum, dlogp_sum, reward_sum, num_rewards, num_kept, bad_sum,
         roll_tokens, roll_forwards, len_sum, trunc_sum) = allreduce_sum(
            [stats["loss"], stats["kl"], stats["clipfrac"], stats["ratio"], stats["tok"], stats["engine_dlogp"],
             sum(rewards), len(rewards), len(samples), num_bad_records, decode_stats["decode_tokens"],
             decode_stats["decode_forwards"], total_resp_len, num_truncated])
        num_tok = max(1.0, tok_sum)
        record = {"step": step, "reward": reward_sum / num_rewards, "kept": int(num_kept),
                  "bad_records": int(bad_sum), "roll_tok_per_fwd": roll_tokens / max(1, roll_forwards),
                  "len": len_sum / num_rewards, "trunc": trunc_sum / num_rewards, "loss_tok": loss_sum / num_tok,
                  "kl": kl_sum / num_tok, "clipfrac": clipfrac_sum / num_tok, "ratio": ratio_sum / num_tok,
                  "gnorm": stats["gnorm"], "engine_dlogp": dlogp_sum / num_tok, "t_roll": round(timing["t_roll"], 1),
                  "t_reward": round(timing["t_reward"], 2), "t_step": round(time.time() - step_start, 1),
                  "wall_s": round(time.time() - PROCESS_START, 1)}
        self.log("[step]", json.dumps(record))
        self.append_jsonl("train_log.jsonl", record)

    def train(self):
        config = self.config
        self.update_checkpoint(self.evaluate(0))
        for step in range(1, config.training.max_steps + 1):
            self.train_step(step)
            if step % config.evaluation.eval_steps == 0 or step == config.training.max_steps:
                self.update_checkpoint(self.evaluate(step))
        self.log("TRAIN_DONE")


def main():
    config = get_config()
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    random.seed(config.experiment.seed + rank)
    torch.manual_seed(config.experiment.seed + rank)
    os.makedirs(config.experiment.output_dir, exist_ok=True)
    if rank == 0:
        OmegaConf.save(config, os.path.join(config.experiment.output_dir, "config.yaml"))
    ElpoTrainer(config).train()
    dist.barrier()
    # Skip the engine teardown.
    os._exit(0)


if __name__ == "__main__":
    main()
