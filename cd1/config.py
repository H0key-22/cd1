"""Config loading. A run yaml is merged over the defaults below and under `key=value` arguments. Relative paths are
resolved against the repository root.
"""
import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from omegaconf import MISSING, DictConfig, OmegaConf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = "runs"
TASKS = ("math", "code")


@dataclass
class ExperimentConfig:
    name: str = MISSING
    output_dir: Optional[str] = None    # runs/<name> if null
    seed: int = 0


@dataclass
class ModelConfig:
    path: str = MISSING
    lora_rank: int = 128
    lora_alpha: int = 64
    gradient_checkpointing: bool = True


@dataclass
class DatasetConfig:
    task: str = "math"


@dataclass
class RolloutConfig:
    prompts_per_gpu: int = 8
    group_size: int = 8                 # rollouts per prompt
    temperature: float = 0.7
    max_new_tokens: int = 1024
    entropy_threshold: float = 0.8
    window_size: int = 16
    engine_memory_fraction: float = 0.42


@dataclass
class TrainingConfig:
    max_steps: int = 500
    learning_rate: float = 5e-6
    weight_decay: float = 0.1
    max_grad_norm: float = 0.2
    clip_range: float = 0.2
    kl_coef: float = 1e-3
    updates_per_step: int = 1
    micro_batch_size: int = 2           # sequences per forward pass


@dataclass
class EvaluationConfig:
    eval_steps: int = 20
    # `ckpt_best` is chosen among the evaluations whose tokens per forward is at least this fraction of the value
    # before training. 0 disables.
    min_tpf_ratio: float = 0.95


@dataclass
class TrainConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


@dataclass
class DecodingConfig:
    order: str = "contiguous"           # contiguous | arbitrary
    temperature: float = 0.1
    max_new_tokens: int = 1024
    entropy_threshold: float = 0.8
    window_size: int = 16


@dataclass
class EvalJob:
    name: str = MISSING
    adapter: Optional[str] = None       # LoRA checkpoint dir, null for the untrained model
    sets: List[str] = field(default_factory=list)


@dataclass
class EvalConfig:
    name: str = MISSING
    output_dir: Optional[str] = None    # runs/eval/<name> if null
    model: str = MISSING
    jobs: List[EvalJob] = field(default_factory=list)
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    num_runs: int = 4                   # runs per set
    seed: int = 0
    limit: int = 0                      # only the first n problems of every set if > 0


def resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def _load(schema: type, argv: Optional[List[str]]) -> DictConfig:
    argv = sys.argv[1:] if argv is None else list(argv)
    cli_conf = OmegaConf.from_cli(argv)
    run_config_path = cli_conf.pop("config", None)
    confs = [OmegaConf.structured(schema)]
    if run_config_path is not None:
        confs.append(OmegaConf.load(run_config_path))
    confs.append(cli_conf)
    return OmegaConf.merge(*confs)


def get_config(argv: Optional[List[str]] = None) -> DictConfig:
    """Load and validate the training config.

    Args:
        argv: `config=<yaml>` and `section.key=value` overrides. Defaults to `sys.argv[1:]`.

    Returns:
        The merged config. Unknown keys and values of the wrong type raise.
    """
    conf = _load(TrainConfig, argv)
    if conf.dataset.task not in TASKS:
        raise ValueError(f"dataset.task={conf.dataset.task!r}: choose from {TASKS}")
    if conf.experiment.output_dir is None:
        conf.experiment.output_dir = os.path.join(RUNS_DIR, conf.experiment.name)
    conf.experiment.output_dir = resolve_path(conf.experiment.output_dir)
    conf.model.path = resolve_path(conf.model.path)
    return conf


def get_eval_config(argv: Optional[List[str]] = None) -> DictConfig:
    """Load the evaluation config, see `get_config`."""
    conf = _load(EvalConfig, argv)
    if conf.output_dir is None:
        conf.output_dir = os.path.join(RUNS_DIR, "eval", conf.name)
    conf.output_dir = resolve_path(conf.output_dir)
    conf.model = resolve_path(conf.model)
    for job in conf.jobs:
        if job.adapter:
            job.adapter = resolve_path(job.adapter)
    return conf
