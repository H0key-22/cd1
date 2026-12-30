# cd1: Reinforcing Causal Diffusion Language Models

<p align="center"><img src="assets/teaser.svg" width="100%"></p>

cd1 trains a causal diffusion language model (CDLM, here [WeDLM](https://github.com/Tencent/WeDLM)) with
reinforcement learning. It has two parts:

- **Contiguous parallel decoding.** Every forward pass commits the longest left-contiguous run of masked positions
  whose entropy is below a threshold (at least the leftmost one). Tokens are committed strictly left to right, and
  several tokens can still be committed by one pass.
- **ELPO (Exact Likelihood Policy Optimization).** Under contiguous decoding the likelihood of a whole decoding
  trajectory is computed exactly in **one** forward pass: the clean prompt and rollout tokens form the causal memory,
  each rollout token gets one `[M]` input, and the `[M]` row of a token attends to the memory before the commit
  boundary of its forward pass and to the `[M]` rows from that boundary up to itself (figure, right). ELPO plugs this
  likelihood into a GRPO-style objective (group-normalised advantages, clipped ratio, KL to the reference model).

## Layout

```
train.sh                   ELPO training (torchrun, one process per GPU)
cd1/train.py               ELPO trainer
evaluate.py / eval.sh      benchmark evaluation (one process per GPU)
generate.py                decode a single prompt and show its decoding trajectory
cd1/nanovllm/              inference engine (KV cache, continuous batching, CUDA graphs)
cd1/inference.py           engine wrapper: generation with decoding trajectories, weight sync with the trainer
cd1/likelihood.py          exact one-forward likelihood of a decoding trajectory
cd1/tasks.py               prompts, datasets, rewards and answer checks
cd1/sandbox.py             sandboxed execution of generated programs and LiveCodeBench judging
cd1/config.py              config loading
configs/train, configs/eval
download_datasets.py       downloads the datasets into data/
dataset/                   one download script per dataset
assets/                    teaser figure
```

The engine is included. Datasets are downloaded by `download_datasets.py`.

## Setup

1. Environment: Python 3.10 with the packages in `requirements.txt` (`flash-attn` is installed with
   `pip install flash-attn --no-build-isolation` after `torch`). Run the commands below from the
   repository root.
2. Directories: all paths in the configs are relative to the repository root. Create these directories, or link
   them to wherever the files live:

| path | content |
| --- | --- |
| `models/` | [WeDLM-7B-Base and WeDLM-8B-Base](https://github.com/Tencent/WeDLM) |
| `runs/` | training runs and evaluation outputs |
| `data/` | datasets, written by step 3 |

3. Datasets (needs network access):

```bash
python download_datasets.py --all
python download_datasets.py --status
```

   `--datasets math gsm8k olympiad mbpp humaneval lcb` downloads a subset. Training needs `math` or `mbpp`.
   `lcb` downloads about 5 GB of raw files and keeps the problems from 2024-08-01 to 2025-05-31 (1.6 GB).

## Inference

```bash
python generate.py --model models/WeDLM-8B-Base \
    --prompt "What is 17 * 24?" --show-forwards
# with an ELPO checkpoint: --adapter <run dir>/ckpt_best
```

`--threshold` is the entropy threshold (0.8 by default). `--order arbitrary` switches to the original WeDLM
selection rule. The script prints the response, the number of forward passes and the tokens per forward.

## Training

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh configs/train/8b_math.yaml     # one process per visible GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh configs/train/7b_math.yaml training.learning_rate=1e-5 experiment.name=my_run
```

| config | model | task | train -> eval |
| --- | --- | --- | --- |
| `7b_math.yaml` | WeDLM-7B-Base | math | MATH train -> MATH-500 |
| `7b_code.yaml` | WeDLM-7B-Base | code | MBPP 474 -> MBPP test 500 |
| `8b_math.yaml` | WeDLM-8B-Base | math | MATH train -> MATH-500 |
| `8b_code.yaml` | WeDLM-8B-Base | code | MBPP 474 -> MBPP test 500 |

Each config lists the full recipe: 4 GPUs x 8 prompts x 8 rollouts per step, temperature 0.7, entropy threshold 0.8,
up to 1024 new tokens; LoRA (rank 128, alpha 64) on all attention and feed-forward projections; AdamW, learning rate
5e-6 (8B code: 1e-5), weight decay 0.1, gradient clip 0.2; ratio clip 0.2, KL weight 1e-3; 500 steps.
Any value can be overridden as `section.key=value`.
Rewards: math = the last `\boxed{}` matches the reference; code = fraction of the test asserts that pass.

Every 20 steps the eval split is decoded greedily. A run directory contains

```
config.yaml        resolved config
train_log.jsonl    one row per step (reward, tokens per forward, KL, ...)
eval_log.jsonl     one row per evaluation (accuracy, tokens per forward)
ckpt_best/         LoRA adapter with the best eval accuracy among the evaluations whose tokens per forward
                   (up to the answer) stay at >= 0.95 x the value before training
                   (evaluation.min_tpf_ratio; 0 = off, as in 8b_code.yaml)
```

`engine_dlogp` in `train_log.jsonl` is the mean absolute difference between the trainer's exact log-probabilities
and the log-probabilities the engine sampled from; it stays near zero when the likelihood is exact.

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash eval.sh configs/eval/8b.yaml
bash eval.sh configs/eval/8b.yaml limit=8 num_runs=1 name=smoke        # quick check
```

A config lists jobs (`adapter: null` = untrained model, else a checkpoint directory) and their evaluation sets:
`math500`, `gsm8k`, `olympiad`, `mbpp` (also scores `mbppplus`), `humaneval` (also scores `humanevalplus`), `lcb`.
Protocol: contiguous decoding, threshold 0.8, temperature 0.1, 4 runs, up to 1024 new
tokens. `results.jsonl` reports per job and set the mean and standard deviation of the accuracy over the runs, the
tokens per forward of the whole response (`tok_per_fwd`) and up to the answer (`tpf_to_answer`).

## Acknowledgements

`cd1/nanovllm` is derived from the [WeDLM](https://github.com/Tencent/WeDLM) inference engine, which builds on
[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) (licenses in `cd1/nanovllm/LICENSE`). Modified files are
marked in their headers. Apart from renamed identifiers, the changes are contiguous decoding, trajectory recording,
fp32 sampling, single-GPU operation inside a distributed trainer and block allocation for the sliding window.
Parts of `cd1/tasks.py` (answer checks) and `cd1/sandbox.py` (execution helpers) are adapted from the WeDLM
evaluation code, which takes its execution helpers from OpenAI [human-eval](https://github.com/openai/human-eval)
(MIT license). The LiveCodeBench prompt, test decoding and test runner follow
[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) (MIT license).

## License

The code is released under the [Apache License 2.0](LICENSE), except `cd1/nanovllm`, which is derived from WeDLM and
remains under the WeDLM license terms in `cd1/nanovllm/LICENSE`.

## Citation

If you find this work useful, please cite our paper ([arXiv:2612.11346](https://arxiv.org/abs/2612.11346)):

```bibtex
@article{he2026cd1,
  title={cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding},
  author={He, Qi and Fang, Yiyang and Liu, Minghao and Jiang, Guanyu and Shen, Zhennan and Kwok, James and Fung, Yi R.},
  journal={arXiv preprint arXiv:2612.11346},
  year={2026}
}
```
