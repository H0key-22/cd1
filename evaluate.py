"""Evaluate the base model and ELPO checkpoints.

Usage:
    python evaluate.py config=configs/eval/7b.yaml [key=value ...]

Each (job, set) unit is claimed through a file in `<out>/claims`, so the same command can run on several GPUs.
"""
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch
from omegaconf import DictConfig

from cd1 import inference, tasks
from cd1.config import get_eval_config

GEN_BATCH = 128
ENGINE_UTIL = 0.85
ENGINE_MAX_MODEL_LEN = 5120
CODE_SETS = ("mbpp", "humaneval", "lcb")


def claim(out_dir: str, unit_name: str) -> bool:
    """Atomically claim a (job, set) unit so that parallel processes do not repeat it."""
    try:
        os.close(os.open(os.path.join(out_dir, "claims", unit_name), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return False
    return True


def run_once(llm, sampling_params, set_name: str, items: List[Dict[str, Any]]):
    rollouts = []
    decode_tokens = 0
    decode_forwards = 0
    for batch_start in range(0, len(items), GEN_BATCH):
        batch = items[batch_start:batch_start + GEN_BATCH]
        rollouts += inference.generate(llm, [item["prompt"] for item in batch], sampling_params, log=True)
        decode_tokens += inference.generate.last_stats["decode_tokens"]
        decode_forwards += inference.generate.last_stats["decode_forwards"]
    task = "code" if set_name in CODE_SETS else "math"
    answer_tokens = 0
    answer_forwards = 0
    for rollout in rollouts:
        answer_len, forwards_to_answer = tasks.answer_stats(llm.tokenizer, task, rollout)
        rollout["answer_len"] = answer_len
        rollout["forwards_to_answer"] = forwards_to_answer
        answer_tokens += answer_len
        answer_forwards += forwards_to_answer
    stats = {"avg_len": float(np.mean([len(rollout["resp_ids"]) for rollout in rollouts])),
             "trunc_frac": float(np.mean([rollout["finish"] == "length" for rollout in rollouts])),
             "tok_per_fwd": decode_tokens / max(1, decode_forwards),
             "tpf_to_answer": answer_tokens / max(1, answer_forwards)}
    return rollouts, stats


def evaluate_set(llm, config: DictConfig, job: DictConfig, set_name: str, sampling_params) -> None:
    """Run `config.num_runs` seeds on one set and append the results to `results.jsonl`."""
    items_fn, score_fn = tasks.EVAL_SETS[set_name]
    items = items_fn()
    if config.limit:
        items = items[:config.limit]
    run_verdicts = []
    run_stats = []
    start_time = time.time()
    gens_path = os.path.join(config.output_dir, f"{job.name}_{set_name}_gens.jsonl")
    with open(gens_path, "w") as gens_file:
        for run_idx in range(config.num_runs):
            torch.manual_seed(config.seed + run_idx)
            rollouts, stats = run_once(llm, sampling_params, set_name, items)
            verdicts = score_fn([rollout["text"] for rollout in rollouts], items)
            run_verdicts.append(verdicts)
            run_stats.append(stats)
            for item_idx, (item, rollout) in enumerate(zip(items, rollouts)):
                row = {"task_id": item["task_id"], "run": run_idx, "seed": config.seed + run_idx,
                       "generation": rollout["text"], "resp_len": len(rollout["resp_ids"]),
                       "finish": rollout["finish"], "forwards": rollout["forwards"],
                       "answer_len": rollout["answer_len"], "forwards_to_answer": rollout["forwards_to_answer"]}
                row.update({scored: values[item_idx] for scored, values in verdicts.items()})
                gens_file.write(json.dumps(row) + "\n")
    gen_time = time.time() - start_time
    for scored in run_verdicts[0]:
        per_problem = np.array([[value for value in verdicts[scored] if value is not None]
                                for verdicts in run_verdicts], dtype=float)
        run_accs = 100 * per_problem.mean(axis=1)
        result = {"name": job.name, "adapter": job.adapter, "set": scored, "n": int(per_problem.shape[1]),
                  "k": config.num_runs, "acc_mean": round(float(run_accs.mean()), 2),
                  "acc_std": round(float(run_accs.std(ddof=1)), 3) if config.num_runs > 1 else None,
                  "run_accs": [round(float(acc), 2) for acc in run_accs],
                  "tok_per_fwd": round(float(np.mean([stats["tok_per_fwd"] for stats in run_stats])), 3),
                  "tpf_to_answer": round(float(np.mean([stats["tpf_to_answer"] for stats in run_stats])), 3),
                  "avg_len": round(float(np.mean([stats["avg_len"] for stats in run_stats])), 1),
                  "trunc_frac": round(float(np.mean([stats["trunc_frac"] for stats in run_stats])), 3),
                  "order": config.decoding.order, "threshold": config.decoding.entropy_threshold,
                  "temp": config.decoding.temperature, "max_new": config.decoding.max_new_tokens,
                  "seed": config.seed,
                  "limit": config.limit, "gen_time_s": round(gen_time, 1)}
        print(json.dumps(result), flush=True)
        with open(os.path.join(config.output_dir, "results.jsonl"), "a") as results_file:
            results_file.write(json.dumps(result) + "\n")


def main():
    config = get_eval_config()
    for job in config.jobs:
        for set_name in job.sets:
            if set_name not in tasks.EVAL_SETS:
                raise ValueError(f"unknown evaluation set {set_name!r}: choose from {sorted(tasks.EVAL_SETS)}")
    os.makedirs(os.path.join(config.output_dir, "claims"), exist_ok=True)
    tasks.set_prompt_model(config.model)
    llm = inference.make_engine(config.model, util=ENGINE_UTIL, window=config.decoding.window_size,
                               max_model_len=ENGINE_MAX_MODEL_LEN, order=config.decoding.order)
    sampling_params = inference.sampling_params(config.decoding.temperature, config.decoding.max_new_tokens,
                                               config.decoding.entropy_threshold, tasks.STOP)
    current_adapter = None
    for job in config.jobs:
        for set_name in job.sets:
            if not claim(config.output_dir, f"{job.name}_{set_name}"):
                continue
            if job.adapter != current_adapter:
                if job.adapter:
                    num_tensors = inference.load_lora_into_engine(llm, config.model, job.adapter)
                    print(f"[{job.name}] merged {num_tensors} LoRA tensors from {job.adapter}", flush=True)
                else:
                    num_tensors = inference.restore_base_weights(llm, config.model)
                    print(f"[{job.name}] restored {num_tensors} base tensors", flush=True)
                current_adapter = job.adapter
            evaluate_set(llm, config, job, set_name, sampling_params)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
