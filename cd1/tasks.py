# Part of the implementation is borrowed from WeDLM (Copyright 2025 Tencent wechat, Apache-2.0) and
# LiveCodeBench (Copyright (c) 2024 LiveCodeBench, MIT).
"""Prompts, datasets, rewards and answer checks.

Training tasks (`TRAIN_TASKS`):
    math: MATH train split -> MATH-500. The reward is 1 if the last `\\boxed{}` matches the reference.
    code: MBPP, tasks 11-510 for evaluation and the other 474 for training. The reward is the fraction of test
        asserts passed by the last Python code block; evaluation requires all of them.

Evaluation sets (`EVAL_SETS`): math500, gsm8k, olympiad, mbpp (+ mbppplus), humaneval (+ humanevalplus), lcb.
"""
import collections
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

from cd1.config import REPO_ROOT
from cd1.sandbox import judge_lcb, run_programs

Item = Dict[str, Any]

SANDBOX_WORKERS = 32
SANDBOX_TIMEOUT_S = 10
PREFILL = "Let me think through the problem step by step.\n\n"
STOP = ["<|im_end|>"]
MATH_INSTRUCTION = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
CODE_INSTRUCTION = ("{text}\n\nYour code should pass these tests:\n\n{tests}\n\n"
                    "First think through the problem step by step. Then write the final solution as a single Python "
                    "code block (```python ... ```).")
HUMANEVAL_INSTRUCTION = ("Complete the following Python function.\n\n```python\n{prompt}```\n\n"
                         "First think through the problem step by step. Then write the complete function "
                         "(including the signature and any needed imports) as a single Python code block "
                         "(```python ... ```).")
# Prompt of the LiveCodeBench code generation task.
LCB_SYSTEM_MESSAGE = ("You are an expert Python programmer. You will be given a question (problem specification) and "
                      "will generate a correct Python program that matches the specification and passes all tests.")
LCB_STARTER_FORMAT = ("You will use the following starter code to write the solution to the problem and enclose "
                      "your code within delimiters.")
LCB_STDIN_FORMAT = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
                    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
                    "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.")
LCB_DIFFICULTIES = ("easy", "medium", "hard")
BOXED_OPEN = "\\boxed{"
FENCE = "```"
DATA_DIR = os.path.join(REPO_ROOT, "data")
MATH_TRAIN_FILE = os.path.join(DATA_DIR, "math_train.jsonl")
MATH500_FILE = os.path.join(DATA_DIR, "math.json")
GSM8K_FILE = os.path.join(DATA_DIR, "gsm8k.jsonl")
OLYMPIAD_FILE = os.path.join(DATA_DIR, "olympiad.jsonl")
MBPP_FILE = os.path.join(DATA_DIR, "mbpp.jsonl")
MBPP_PLUS_FILE = os.path.join(DATA_DIR, "mbpp_plus.jsonl")
HUMANEVAL_FILE = os.path.join(DATA_DIR, "humaneval.jsonl")
HUMANEVAL_PLUS_FILE = os.path.join(DATA_DIR, "humaneval_plus.jsonl.gz")
LCB_FILE = os.path.join(DATA_DIR, "lcb.jsonl")
LCB_TESTS_DIR = os.path.join(DATA_DIR, "lcb_tests")
MBPP_TEST_TASKS = (11, 510)
MBPP_TRAIN_SIZE = 474
NUMERIC_TOL = 1e-6
GSM8K_ATOL = 1e-6

_PROMPT_MODEL = {"dir": None, "tokenizer": None}


def set_prompt_model(model_dir: str) -> None:
    """Select the model whose chat template is used to build prompts."""
    if model_dir != _PROMPT_MODEL["dir"]:
        _PROMPT_MODEL["dir"] = model_dir
        _PROMPT_MODEL["tokenizer"] = None


def prompt_tokenizer():
    if _PROMPT_MODEL["dir"] is None:
        raise RuntimeError("call tasks.set_prompt_model(model_dir) before building prompts")
    if _PROMPT_MODEL["tokenizer"] is None:
        from transformers import AutoTokenizer
        _PROMPT_MODEL["tokenizer"] = AutoTokenizer.from_pretrained(_PROMPT_MODEL["dir"])
    return _PROMPT_MODEL["tokenizer"]


def chat_prompt(message: str, system_message: Optional[str] = None) -> str:
    """Render a single-turn chat prompt followed by the assistant prefix `PREFILL`."""
    conversation = [{"role": "user", "content": message}]
    if system_message is not None:
        conversation.insert(0, {"role": "system", "content": system_message})
    rendered = prompt_tokenizer().apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    return rendered + PREFILL


def _read_jsonl(path: str) -> List[Tuple[int, Dict[str, Any]]]:
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.strip():
                rows.append((idx, json.loads(line)))
    return rows


# Math
def last_boxed_span(text: str) -> Optional[Tuple[int, int]]:
    """Return (content start, end after the closing brace) of the last `\\boxed{...}`, or None."""
    start = text.rfind(BOXED_OPEN)
    if start < 0:
        return None
    depth = 1
    content_start = start + len(BOXED_OPEN)
    for char_idx in range(content_start, len(text)):
        if text[char_idx] == "{":
            depth += 1
        elif text[char_idx] == "}":
            depth -= 1
            if depth == 0:
                return content_start, char_idx + 1
    return None


def _unwrap_braces(answer: str) -> str:
    while answer.startswith("{") and answer.endswith("}"):
        depth = 0
        for char in answer[:-1]:
            depth += (char == "{") - (char == "}")
            if depth == 0:
                return answer
        answer = answer[1:-1]
    return answer


def last_boxed(text: str) -> Optional[str]:
    span = last_boxed_span(text)
    return None if span is None else _unwrap_braces(text[span[0]:span[1] - 1])


def strip_string(string: str) -> str:
    if not isinstance(string, str):
        return ""

    string = string.replace("\n", "").replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "").replace("$", "")
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" ", "")
    string = re.sub(r"(\d),(\d)", r"\1\2", string)

    while string.startswith("{") and string.endswith("}"):
        count = 0
        is_single_pair = True
        for i, c in enumerate(string):
            if c == "{":
                count += 1
            elif c == "}":
                count -= 1
                if count == 0 and i < len(string) - 1:
                    is_single_pair = False
                    break
        if is_single_pair and count == 0:
            string = string[1:-1]
        else:
            break
    return string


def is_equiv(pred: Optional[str], gold: Optional[str]) -> bool:
    if pred is None or gold is None:
        return False
    return strip_string(pred) == strip_string(gold)


def math_items(split: str) -> List[Item]:
    if split == "test":
        with open(MATH500_FILE) as f:
            rows = json.load(f)
        task_prefix = None
    else:
        rows = [row for _, row in _read_jsonl(MATH_TRAIN_FILE)]
        task_prefix = "math_train_"
    items = []
    for idx, row in enumerate(rows):
        span = last_boxed_span(row["solution"])
        if span is None:
            continue
        answer = row["solution"][span[0]:span[1] - 1]
        task_id = idx if task_prefix is None else f"{task_prefix}{idx:04d}"
        items.append({"task_id": task_id, "problem": row["problem"], "answer": answer,
                      "prompt": chat_prompt(MATH_INSTRUCTION.format(problem=row["problem"]))})
    return items


def math_correct(generation: str, answer: str) -> float:
    boxed = last_boxed(generation)
    return float(boxed is not None and is_equiv(boxed, answer))


def math_correct_batch(generations: List[str], answers: List[str]) -> List[float]:
    return [math_correct(generation, answer) for generation, answer in zip(generations, answers)]


def _extract_number(text: str, first: bool = False) -> str:
    numbers = re.findall(r"-?(?:\d+\.?\d*|\.\d+)", str(text).replace(",", ""))
    if not numbers:
        return "NULL"
    return numbers[0] if first else numbers[-1]


def _gsm8k_number(text: str) -> str:
    text = str(text)
    if "####" in text:
        number = _extract_number(text.split("####")[-1].strip(), first=True)
        if number != "NULL":
            return number
    return _extract_number(text)


def gsm8k_equal(pred: str, refer: str) -> bool:
    if pred == "NULL" or refer == "NULL":
        return False
    try:
        return abs(float(pred) - float(refer)) < GSM8K_ATOL
    except ValueError:
        return pred == refer


def gsm8k_items() -> List[Item]:
    items = []
    for idx, row in _read_jsonl(GSM8K_FILE):
        items.append({"task_id": f"gsm8k_test_{idx:04d}", "question": row["question"], "answer": row["answer"],
                      "prompt": chat_prompt(MATH_INSTRUCTION.format(problem=row["question"]))})
    return items


def gsm8k_correct(generation: str, answer: str) -> float:
    boxed = last_boxed(generation)
    if boxed is None:
        return 0.0
    prediction = _gsm8k_number(boxed.split("Question:")[0])
    return float(gsm8k_equal(prediction, _gsm8k_number(answer)))


def olympiad_items() -> List[Item]:
    items = []
    for idx, row in _read_jsonl(OLYMPIAD_FILE):
        answer = row["final_answer"]
        if isinstance(answer, list):
            answer = ", ".join(answer)
        items.append({"task_id": f"olympiad_{idx}", "answer": str(answer),
                      "prompt": chat_prompt(MATH_INSTRUCTION.format(problem=row["question"]))})
    return items


def _numeric_value(text: str) -> Optional[float]:
    try:
        return float(strip_string(text).replace(",", ""))
    except ValueError:
        return None


def math_or_numeric_correct(generation: str, answer: str) -> float:
    """Like `math_correct`, but numerically equal answers also count."""
    boxed = last_boxed(generation)
    if boxed is None:
        return 0.0
    if is_equiv(boxed, answer):
        return 1.0
    predicted = _numeric_value(boxed)
    reference = _numeric_value(answer)
    return float(predicted is not None and reference is not None and abs(predicted - reference) < NUMERIC_TOL)


# Code
_FENCE_OPEN = re.compile(r"```[ \t]*([A-Za-z0-9_+.-]*)[ \t]*\r?\n")
PYTHON_FENCE_TAGS = ("", "python", "python3", "py")
_DEF_LINE = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]", re.M)


def complete_code_blocks(generation: str) -> List[Tuple[str, str]]:
    """Return (language tag, content) of every closed fenced block, in order."""
    blocks = []
    search_from = 0
    while True:
        opening = _FENCE_OPEN.search(generation, search_from)
        if opening is None:
            break
        closing = generation.find(FENCE, opening.end())
        if closing < 0:
            break
        search_from = closing + len(FENCE)
        blocks.append((opening.group(1).lower(), generation[opening.end():closing]))
    return blocks


def extract_code(generation: str) -> str:
    """Return the last closed Python block that defines a function, else the last closed Python block."""
    python_blocks = [content for tag, content in complete_code_blocks(generation) if tag in PYTHON_FENCE_TAGS]
    def_blocks = [content for content in python_blocks if _DEF_LINE.search(content)]
    chosen = def_blocks or python_blocks
    return chosen[-1].strip() if chosen else ""


def build_test_program(code: str, test_setup_code: str, test_list: List[str]) -> str:
    program = code.rstrip() + "\n"
    if test_setup_code:
        program += test_setup_code.rstrip() + "\n"
    if test_list:
        program += "\n".join(test_list) + "\n"
    return program


def mbpp_items() -> List[Item]:
    items = []
    for _, row in _read_jsonl(MBPP_FILE):
        answer = {"task_id": row["task_id"], "test_list": list(row["test_list"]),
                  "test_setup_code": row.get("test_setup_code") or ""}
        message = CODE_INSTRUCTION.format(text=row["text"].strip(), tests="\n".join(answer["test_list"]))
        items.append({"task_id": row["task_id"], "text": row["text"], "answer": answer,
                      "prompt": chat_prompt(message)})
    return items


def mbpp_split(items: List[Item]) -> Tuple[List[Item], List[Item]]:
    first, last = MBPP_TEST_TASKS
    test = [item for item in items if first <= int(item["task_id"]) <= last]
    train = [item for item in items if not first <= int(item["task_id"]) <= last]
    assert len(train) == MBPP_TRAIN_SIZE and len(test) == last - first + 1, (len(train), len(test))
    return train, test


def mbpp_correct_batch(generations: List[str], answers: List[Dict[str, Any]]) -> List[float]:
    programs = [build_test_program(extract_code(generation), answer["test_setup_code"], answer["test_list"])
                for generation, answer in zip(generations, answers)]
    results = run_programs(programs, timeout=SANDBOX_TIMEOUT_S, workers=SANDBOX_WORKERS)
    return [float(key == "pass") for key in results]


def mbpp_passrate_batch(generations: List[str], answers: List[Dict[str, Any]]) -> List[float]:
    """Fraction of test asserts passed, each assert run as its own program."""
    programs = []
    owner = []
    for gen_idx, (generation, answer) in enumerate(zip(generations, answers)):
        code = extract_code(generation)
        for test in answer["test_list"]:
            programs.append(build_test_program(code, answer["test_setup_code"], [test]))
            owner.append(gen_idx)
    results = run_programs(programs, timeout=SANDBOX_TIMEOUT_S, workers=SANDBOX_WORKERS)
    num_tests = [0] * len(generations)
    num_passed = [0] * len(generations)
    for gen_idx, key in zip(owner, results):
        num_tests[gen_idx] += 1
        num_passed[gen_idx] += (key == "pass")
    return [num_passed[idx] / num_tests[idx] if num_tests[idx] else 0.0 for idx in range(len(generations))]


def _run_evalplus(dataset: str, solutions: List[Dict[str, str]], extra_env: Dict[str, str]) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        samples_path = os.path.join(tmp_dir, "samples.jsonl")
        with open(samples_path, "w") as f:
            for solution in solutions:
                f.write(json.dumps(solution) + "\n")
        command = [sys.executable, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", samples_path]
        subprocess.run(command, env=dict(os.environ, **extra_env), check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE)
        with open(samples_path.replace(".jsonl", "_eval_results.json")) as f:
            return json.load(f)["eval"]


def _plus_passed(result: Dict[str, Any]) -> float:
    return float(result["base_status"] == "pass" and result["plus_status"] == "pass")


def mbpp_plus_verdicts(generations: List[str], items: List[Item]) -> Dict[int, float]:
    """Score the items that are part of MBPP+ with evalplus.

    Returns:
        A mapping from item index to 0/1. Items outside MBPP+ are absent.
    """
    plus_ids = [row["task_id"] for _, row in _read_jsonl(MBPP_PLUS_FILE)]
    plus_set = set(plus_ids)
    samples = {}
    for item_idx, (generation, item) in enumerate(zip(generations, items)):
        task_id = f"Mbpp/{item['task_id']}"
        if task_id in plus_set:
            samples[task_id] = (item_idx, extract_code(generation))
    # evalplus needs a solution for every task.
    solutions = [{"task_id": task_id, "solution": samples[task_id][1] if task_id in samples else ""}
                 for task_id in plus_ids]
    eval_results = _run_evalplus("mbpp", solutions, {"MBPP_OVERRIDE_PATH": MBPP_PLUS_FILE})
    return {item_idx: _plus_passed(eval_results[task_id][0]) for task_id, (item_idx, _) in samples.items()}


def humaneval_items() -> List[Item]:
    items = []
    for _, row in _read_jsonl(HUMANEVAL_FILE):
        answer = {"task_id": row["task_id"], "test": row["test"], "entry_point": row["entry_point"]}
        items.append({"task_id": row["task_id"], "answer": answer,
                      "prompt": chat_prompt(HUMANEVAL_INSTRUCTION.format(prompt=row["prompt"]))})
    return items


def humaneval_correct_batch(generations: List[str], answers: List[Dict[str, Any]]) -> List[float]:
    programs = [f"{extract_code(generation)}\n\n{answer['test']}\n\ncheck({answer['entry_point']})\n"
                for generation, answer in zip(generations, answers)]
    results = run_programs(programs, timeout=SANDBOX_TIMEOUT_S, workers=SANDBOX_WORKERS)
    return [float(key == "pass") for key in results]


def humaneval_plus_batch(generations: List[str], answers: List[Dict[str, Any]]) -> List[float]:
    solutions = [{"task_id": answer["task_id"], "solution": extract_code(generation)}
                 for generation, answer in zip(generations, answers)]
    covered = {solution["task_id"] for solution in solutions}
    # evalplus needs a solution for every task.
    all_task_ids = [row["task_id"] for _, row in _read_jsonl(HUMANEVAL_FILE)]
    solutions += [{"task_id": task_id, "solution": ""} for task_id in all_task_ids if task_id not in covered]
    eval_results = _run_evalplus("humaneval", solutions, {"HUMANEVAL_OVERRIDE_PATH": HUMANEVAL_PLUS_FILE})
    num_seen = collections.Counter()
    verdicts = []
    for answer in answers:
        result = eval_results[answer["task_id"]][num_seen[answer["task_id"]]]
        num_seen[answer["task_id"]] += 1
        verdicts.append(_plus_passed(result))
    return verdicts


def lcb_message(row: Dict[str, Any]) -> str:
    message = f"### Question:\n{row['question_content']}\n\n"
    if row["starter_code"]:
        message += f"### Format: {LCB_STARTER_FORMAT}\n```python\n{row['starter_code']}\n```\n\n"
    else:
        message += f"### Format: {LCB_STDIN_FORMAT}\n```python\n# YOUR CODE HERE\n```\n\n"
    return message + "### Answer: (use the provided format with backticks)\n\n"


def lcb_items() -> List[Item]:
    items = []
    for _, row in _read_jsonl(LCB_FILE):
        answer = {"question_id": row["question_id"], "difficulty": row["difficulty"], "num_tests": row["num_tests"]}
        items.append({"task_id": f"lcb_{row['question_id']}", "answer": answer,
                      "prompt": chat_prompt(lcb_message(row), LCB_SYSTEM_MESSAGE)})
    return items


def lcb_extract_code(generation: str) -> str:
    """Return the text between the last two lines that contain a code fence."""
    lines = generation.split("\n")
    fence_lines = [line_idx for line_idx, line in enumerate(lines) if FENCE in line]
    if len(fence_lines) < 2:
        return ""
    return "\n".join(lines[fence_lines[-2] + 1:fence_lines[-1]])


def lcb_correct_batch(generations: List[str], answers: List[Dict[str, Any]]) -> List[float]:
    codes = [lcb_extract_code(generation) for generation in generations]
    judged = [idx for idx, code in enumerate(codes) if code.strip()]
    samples = [{"question_id": answers[idx]["question_id"], "code": codes[idx],
                "num_tests": answers[idx]["num_tests"]} for idx in judged]
    outcomes = judge_lcb(samples, LCB_TESTS_DIR)
    verdicts = [0.0] * len(generations)
    for idx, outcome in zip(judged, outcomes):
        verdicts[idx] = float(outcome["passed"])
    return verdicts


def answer_end(task: str, text: str) -> Optional[int]:
    """Return the character offset where the answer of a response ends, or None if there is no answer.

    For code this is the end of the last closed code block, for math the end of the line with the last boxed
    answer. Used to measure tokens per forward up to the answer.
    """
    if task == "code":
        num_fences = text.count(FENCE)
        if num_fences < 2:
            return None
        last_fence = text.rfind(FENCE)
        if num_fences % 2 == 1:
            last_fence = text.rfind(FENCE, 0, last_fence)
        return last_fence + len(FENCE)
    box_pos = text.rfind(BOXED_OPEN)
    if box_pos < 0:
        return None
    line_end = text.find("\n", box_pos)
    return len(text) if line_end < 0 else line_end


def answer_stats(tokenizer, task: str, rollout: Dict[str, Any]) -> Tuple[int, int]:
    """Return the number of tokens and forward passes up to the end of the answer of a logged rollout."""
    resp_len = len(rollout["resp_ids"])
    end = answer_end(task, rollout["text"])
    answer_len = resp_len
    if end is not None:
        answer_len = min(resp_len, len(tokenizer.encode(rollout["text"][:end], add_special_tokens=False)))
    num_forwards = len(set(rollout["commit"][:answer_len]))
    return answer_len, max(1, num_forwards)


def _math_train_task() -> Tuple[List[Item], List[Item]]:
    return math_items("train"), math_items("test")


def _code_train_task() -> Tuple[List[Item], List[Item]]:
    return mbpp_split(mbpp_items())


# task -> items: () -> (train, eval); reward and correct: (generations, answers) -> scores
TRAIN_TASKS: Dict[str, Dict[str, Callable]] = {
    "math": {"items": _math_train_task, "reward": math_correct_batch, "correct": math_correct_batch},
    "code": {"items": _code_train_task, "reward": mbpp_passrate_batch, "correct": mbpp_correct_batch},
}


def _score_math500(generations, items):
    return {"math500": math_correct_batch(generations, [item["answer"] for item in items])}


def _score_gsm8k(generations, items):
    return {"gsm8k": [gsm8k_correct(generation, item["answer"]) for generation, item in zip(generations, items)]}


def _score_olympiad(generations, items):
    return {"olympiad": [math_or_numeric_correct(generation, item["answer"])
                         for generation, item in zip(generations, items)]}


def _score_mbpp(generations, items):
    plus = mbpp_plus_verdicts(generations, items)
    return {"mbpp": mbpp_correct_batch(generations, [item["answer"] for item in items]),
            "mbppplus": [plus.get(item_idx) for item_idx in range(len(items))]}


def _score_humaneval(generations, items):
    answers = [item["answer"] for item in items]
    return {"humaneval": humaneval_correct_batch(generations, answers),
            "humanevalplus": humaneval_plus_batch(generations, answers)}


def _score_lcb(generations, items):
    verdicts = lcb_correct_batch(generations, [item["answer"] for item in items])
    scores = {"lcb": verdicts}
    for difficulty in LCB_DIFFICULTIES:
        scores[f"lcb_{difficulty}"] = [verdict if item["answer"]["difficulty"] == difficulty else None
                                       for verdict, item in zip(verdicts, items)]
    return scores


# set -> (items fn, score fn). A score fn returns {scored set: per-item 0/1, None if the item is not in that set}.
EVAL_SETS: Dict[str, Tuple[Callable, Callable]] = {
    "math500": (lambda: math_items("test"), _score_math500),
    "gsm8k": (gsm8k_items, _score_gsm8k),
    "olympiad": (olympiad_items, _score_olympiad),
    "mbpp": (lambda: mbpp_split(mbpp_items())[1], _score_mbpp),
    "humaneval": (humaneval_items, _score_humaneval),
    "lcb": (lcb_items, _score_lcb),
}
