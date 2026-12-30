"""Generate a response for one prompt.

Usage:
    python generate.py --model <model dir> --prompt "What is 17 * 23?" [--adapter <ckpt dir>] [--show-forwards]
"""
import argparse

from cd1 import inference, tasks

ENGINE_UTIL = 0.85
WINDOW = 16
ENGINE_MAX_MODEL_LEN = 5120


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="base model dir")
    parser.add_argument("--prompt", required=True, help="user message")
    parser.add_argument("--adapter", default=None, help="LoRA checkpoint dir")
    parser.add_argument("--threshold", type=float, default=0.8, help="entropy threshold")
    parser.add_argument("--temp", type=float, default=0.0, help="sampling temperature, 0 for greedy")
    parser.add_argument("--max-new", type=int, default=1024)
    parser.add_argument("--order", default="contiguous", choices=inference.ORDERS)
    parser.add_argument("--show-forwards", action="store_true", help="print the tokens of every forward pass")
    return parser.parse_args()


def main():
    args = parse_args()
    tasks.set_prompt_model(args.model)
    llm = inference.make_engine(args.model, util=ENGINE_UTIL, window=WINDOW, max_model_len=ENGINE_MAX_MODEL_LEN,
                               order=args.order)
    if args.adapter:
        inference.load_lora_into_engine(llm, args.model, args.adapter)
    sampling_params = inference.sampling_params(args.temp, args.max_new, args.threshold, tasks.STOP)
    rollout = inference.generate(llm, [tasks.chat_prompt(args.prompt)], sampling_params, log=True)[0]
    print(tasks.PREFILL + rollout["text"])
    num_tokens = len(rollout["resp_ids"])
    print(f"\n[{num_tokens} tokens, {rollout['forwards']} forward passes, "
          f"{num_tokens / max(1, rollout['forwards']):.2f} tokens per forward]")
    if args.show_forwards:
        boundaries = sorted(set(rollout["commit"]))
        for forward_idx, boundary in enumerate(boundaries):
            token_ids = [token for token, commit in zip(rollout["resp_ids"], rollout["commit"]) if commit == boundary]
            print(f"forward {forward_idx + 1:4d}: {llm.tokenizer.decode(token_ids)!r}")


if __name__ == "__main__":
    main()
