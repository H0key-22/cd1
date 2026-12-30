# Part of the implementation is borrowed from WeDLM (Copyright 2025 Tencent wechat, Apache-2.0),
# OpenAI human-eval (Copyright (c) OpenAI, MIT) and LiveCodeBench (Copyright (c) 2024 LiveCodeBench, MIT).
"""Sandboxed execution of generated programs.

`run_programs` and `judge_lcb` start one short-lived runner process (this file run as a script). The runner forks
a fresh child per job, with its own session, resource limits and a hard wall-clock kill, so the caller never
executes model-written code itself.
"""
import ast
import builtins
import contextlib
import gzip
import io
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import mock_open, patch

RESULT_KEYS = ("pass", "wrong_answer", "failed", "timeout")
FILE_SIZE_LIMIT = 64 * 2**20
POLL_INTERVAL_S = 0.002
PIPE_READ_BYTES = 65536
# Per-test time limit and worker count of the LiveCodeBench evaluation.
LCB_TIMEOUT_S = 6
LCB_WORKERS = 16
LCB_TEST_LOAD_SLACK_S = 10
LCB_INT_MAX_STR_DIGITS = 50000
LCB_MAX_PAYLOAD_CHARS = 16000
LCB_MAX_MESSAGE_CHARS = 1000
# Result codes of a LiveCodeBench test, next to True for a passed test.
LCB_WRONG_ANSWER = -2
LCB_TIMEOUT = -3
LCB_RUNTIME_ERROR = -4
LCB_ERROR_STATUS = {-1: "global_timeout", LCB_WRONG_ANSWER: "wrong_answer", LCB_TIMEOUT: "timeout",
                    LCB_RUNTIME_ERROR: "runtime_error"}
LCB_STAR_IMPORTS = ("string", "re", "datetime", "collections", "heapq", "bisect", "copy", "math", "random",
                    "statistics", "itertools", "functools", "operator", "io", "sys", "json", "builtins", "typing")
LCB_PLAIN_IMPORTS = ("string", "re", "datetime", "collections", "heapq", "bisect", "copy", "math", "random",
                     "statistics", "itertools", "functools", "operator", "io", "sys", "json")
LCB_PRELUDE = ("".join(f"from {module} import *\n" for module in LCB_STAR_IMPORTS)
               + "".join(f"import {module}\n" for module in LCB_PLAIN_IMPORTS) + "sys.setrecursionlimit(50000)\n")
LCB_DISABLED_OS_FUNCS = ("kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork",
                         "forkpty", "killpg", "rename", "renames", "truncate", "replace", "unlink", "fchmod",
                         "fchown", "chmod", "chown", "chroot", "lchflags", "lchmod", "lchown", "getcwd", "chdir")
LCB_BLOCKED_MODULES = ("ipdb", "joblib", "resource", "psutil", "tkinter")
_ENV_DROP = ("LOCAL_RANK", "RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK",
             "ROLE_RANK", "ROLE_WORLD_SIZE", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT",
             "TORCHELASTIC_MAX_RESTARTS", "NCCL_SOCKET_IFNAME", "NCCL_DEBUG")
_SINGLE_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_DISABLED_OS_FUNCS = ("kill", "killpg", "system", "fork", "forkpty", "remove", "unlink", "rmdir", "removedirs",
                      "rename", "renames", "replace", "truncate", "putenv", "chmod", "chown", "lchown", "fchmod",
                      "fchown", "setuid")
_DISABLED_SHUTIL_FUNCS = ("rmtree", "move", "chown")


class TimeOutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):

    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        return False


class redirect_stdin(contextlib._RedirectStream):
    _stream = "stdin"


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


@contextlib.contextmanager
def time_limit(seconds: float):

    def signal_handler(signum, frame):
        raise TimeOutException("Time out!")

    signal.signal(signal.SIGALRM, signal_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def execute(program: str, timeout: float) -> str:
    """Run a program in the current process and return its result key."""
    try:
        exec_globals = {}
        with swallow_io():
            with time_limit(timeout):
                exec(program, exec_globals)
        return "pass"
    except TimeOutException:
        return "timeout"
    except AssertionError:
        return "wrong_answer"
    except Exception:
        return "failed"


def _limit_resources(mem_gb: Optional[float]) -> None:
    if mem_gb:
        mem_bytes = int(mem_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE_LIMIT, FILE_SIZE_LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _disable_destructive_calls() -> None:
    for func_name in _DISABLED_OS_FUNCS:
        if hasattr(os, func_name):
            setattr(os, func_name, None)
    for func_name in _DISABLED_SHUTIL_FUNCS:
        setattr(shutil, func_name, None)
    subprocess.Popen = None
    builtins.help = None


def _drain(read_fd: int, chunks: List[bytes]) -> None:
    while True:
        try:
            chunk = os.read(read_fd, PIPE_READ_BYTES)
        except (BlockingIOError, OSError):
            return
        if not chunk:
            return
        chunks.append(chunk)


def _fork_all(order: List[int], child_fn: Callable[[int], bytes], deadlines: List[float],
              workers: int) -> List[Optional[bytes]]:
    """Run `child_fn(job_idx)` in one forked child per job.

    Returns:
        The bytes each child reported, or None for a child killed at its deadline.
    """
    outputs = [b""] * len(order)
    base_dir = tempfile.mkdtemp(prefix="cd1_exec_")
    pending = list(order)
    running = {}
    # Bound here so the child can still report and exit after the program rebinds them.
    os_write = os.write
    os_exit = os._exit
    os_dup2 = os.dup2
    try:
        while pending or running:
            while pending and len(running) < workers:
                job_idx = pending.pop(0)
                child_dir = os.path.join(base_dir, str(job_idx))
                os.mkdir(child_dir)
                read_fd, write_fd = os.pipe()
                pid = os.fork()
                if pid == 0:
                    try:
                        os.close(read_fd)
                        os.setsid()
                        devnull_fd = os.open(os.devnull, os.O_RDWR)
                        for fd in (0, 1, 2):
                            os_dup2(devnull_fd, fd)
                        os.chdir(child_dir)
                        payload = child_fn(job_idx)
                        while payload:
                            num_written = os_write(write_fd, payload)
                            payload = payload[num_written:]
                    except BaseException:
                        pass
                    finally:
                        os_exit(0)
                os.close(write_fd)
                os.set_blocking(read_fd, False)
                running[pid] = (job_idx, read_fd, time.monotonic() + deadlines[job_idx], [])
            time.sleep(POLL_INTERVAL_S)
            now = time.monotonic()
            for pid, (job_idx, read_fd, deadline, chunks) in list(running.items()):
                _drain(read_fd, chunks)
                # WNOWAIT keeps the child a zombie, so its process group id cannot be reused before killpg.
                done = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
                if not done and now < deadline:
                    continue
                if done:
                    _drain(read_fd, chunks)
                    outputs[job_idx] = b"".join(chunks)
                else:
                    outputs[job_idx] = None
                try:
                    os.killpg(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                os.waitpid(pid, 0)
                os.close(read_fd)
                del running[pid]
    finally:
        shutil.rmtree(base_dir, ignore_errors=True)
    return outputs


def _call_runner(request: Dict[str, Any], timeout: float) -> List[Any]:
    env = {key: value for key, value in os.environ.items() if key not in _ENV_DROP}
    env["CUDA_VISIBLE_DEVICES"] = ""
    for key in _SINGLE_THREAD_ENV:
        env[key] = "1"
    proc = subprocess.run([sys.executable, os.path.abspath(__file__)], input=json.dumps(request).encode(),
                          capture_output=True, env=env, cwd=tempfile.gettempdir(), timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"sandbox runner failed ({proc.returncode}): {proc.stderr.decode()[-2000:]}")
    return json.loads(proc.stdout.decode().strip().splitlines()[-1])


def _run_programs(programs: List[str], timeout: float, slack: float, workers: int, mem_gb: Optional[float],
                  guard: bool) -> List[str]:

    def child(job_idx: int) -> bytes:
        if guard:
            _limit_resources(mem_gb)
            _disable_destructive_calls()
        return execute(programs[job_idx], timeout).encode()

    outputs = _fork_all(list(range(len(programs))), child, [timeout + slack] * len(programs), workers)
    results = []
    for output in outputs:
        if output is None:
            results.append("timeout")
        else:
            key = output.decode(errors="replace")
            results.append(key if key in RESULT_KEYS else "failed")
    return results


def run_programs(programs: List[str], timeout: float = 10, slack: float = 5.0, workers: int = 32,
                 mem_gb: Optional[float] = 8, guard: bool = True) -> List[str]:
    """Execute programs in sandboxed child processes.

    Args:
        programs: Python sources, each including its tests.
        timeout: Time limit of one program in seconds.
        slack: Extra wall-clock time before a child is killed.
        workers: Maximum number of concurrent children.
        mem_gb: Address-space limit of a child in GiB.
        guard: Whether to apply resource limits and disable destructive calls in the child.

    Returns:
        One of "pass", "wrong_answer", "failed" or "timeout" per program.
    """
    if not programs:
        return []
    num_workers = max(1, min(workers, len(programs)))
    request = {"kind": "programs", "programs": programs, "timeout": timeout, "slack": slack, "workers": num_workers,
               "mem_gb": mem_gb, "guard": guard}
    num_waves = -(-len(programs) // num_workers)
    return _call_runner(request, num_waves * (timeout + slack + 5) + 60)


# LiveCodeBench test runner, following `lcb_runner/evaluation/testing_util.py` of LiveCodeBench.
class _CapturedStdout(list):

    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = io.StringIO()
        self._stringio.close = lambda x: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio
        sys.stdout = self._stdout


class _StdinBuffer:

    def __init__(self, inputs: str):
        self.inputs = inputs.encode("utf-8")

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self.inputs.split(b"\n")[0] + b"\n"


class _Stdin:

    def __init__(self, inputs: str):
        self.inputs = inputs
        self._stringio = io.StringIO(inputs)
        self.buffer = _StdinBuffer(inputs)

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self._stringio.readline(*args)

    def readlines(self, *args):
        return self.inputs.split("\n")

    def __getattr__(self, name):
        return getattr(self._stringio, name)


def _lcb_alarm_handler(signum, frame):
    raise TimeOutException


def _lcb_guard() -> None:
    builtins.quit = None
    builtins.help = None
    os.environ["OMP_NUM_THREADS"] = "1"
    for func_name in LCB_DISABLED_OS_FUNCS:
        setattr(os, func_name, None)
    for func_name in _DISABLED_SHUTIL_FUNCS:
        setattr(shutil, func_name, None)
    subprocess.Popen = None
    for module_name in LCB_BLOCKED_MODULES:
        sys.modules[module_name] = None


def _lcb_inline_main_block(code: str) -> str:
    """Replace a trailing `if __name__ == '__main__':` block by its body."""
    try:
        tree = ast.parse(code)
        last_block = tree.body[-1]
        if isinstance(last_block, ast.If) and ast.unparse(last_block.test).strip() == "__name__ == '__main__'":
            code = ast.unparse(tree.body[:-1]) + "\n" + ast.unparse(last_block.body)
    except Exception:
        pass
    return code


def _lcb_wrap_in_function(code: str) -> str:
    """Move everything except the imports into `wrapped_function`."""
    try:
        import_stmts = []
        other_stmts = []
        for stmt in ast.parse(code).body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                other_stmts.append(stmt)
        arguments = ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[])
        function = ast.FunctionDef(name="wrapped_function", args=arguments, body=other_stmts, decorator_list=[],
                                   lineno=-1)
        return LCB_PRELUDE + "\n" + ast.unparse(import_stmts) + "\n" + ast.unparse(function)
    except Exception:
        return code


def _lcb_compile(code: str, timeout: int):
    signal.alarm(timeout)
    try:
        module = ModuleType("tmp_sol", "")
        exec(code, module.__dict__)
        solution = module.Solution() if "class Solution" in code else module
    finally:
        signal.alarm(0)
    return solution


def _lcb_call_with_stdin(method: Callable, inputs: str):
    line_iterator = iter(inputs.split("\n"))

    @patch("builtins.open", mock_open(read_data=inputs))
    @patch("sys.stdin", _Stdin(inputs))
    @patch("sys.stdin.readline", lambda *args: next(line_iterator))
    @patch("sys.stdin.readlines", lambda *args: inputs.split("\n"))
    @patch("sys.stdin.read", lambda *args: inputs)
    def call(target):
        try:
            return target()
        except SystemExit:
            pass

    return call(method)


def _lcb_error_code(error: Exception) -> int:
    return LCB_TIMEOUT if "timeoutexception" in repr(error).lower() else LCB_RUNTIME_ERROR


def _lcb_stripped_lines(text: str) -> List[str]:
    return [line.strip() for line in text.strip().split("\n")]


def _lcb_same_output(prediction: str, expected: str) -> bool:
    """Compare stdout line by line, exactly or as decimal numbers."""
    prediction_lines = _lcb_stripped_lines(prediction)
    expected_lines = _lcb_stripped_lines(expected)
    if len(prediction_lines) != len(expected_lines):
        return False
    for prediction_line, expected_line in zip(prediction_lines, expected_lines):
        if prediction_line == expected_line:
            continue
        try:
            prediction_numbers = [Decimal(element) for element in prediction_line.split()]
            expected_numbers = [Decimal(element) for element in expected_line.split()]
        except Exception:
            return False
        if prediction_numbers != expected_numbers:
            return False
    return True


def _lcb_grade_call_based(code: str, inputs: List[str], outputs: List[str], fn_name: str,
                          timeout: int) -> Tuple[List[Any], str]:
    solution = _lcb_compile(LCB_PRELUDE + "\n\n" + code, timeout)
    method = getattr(solution, fn_name)
    all_args = [[json.loads(line) for line in test_input.split("\n")] for test_input in inputs]
    all_expected = [json.loads(output) for output in outputs]
    results = []
    for args, expected in zip(all_args, all_expected):
        signal.alarm(timeout)
        try:
            prediction = method(*args)
            signal.alarm(0)
            if isinstance(prediction, tuple):
                prediction = list(prediction)
            is_correct = prediction == expected
            results.append(is_correct)
            if not is_correct:
                return results, "Wrong Answer"
        except Exception as error:
            signal.alarm(0)
            results.append(_lcb_error_code(error))
            return results, repr(error)
        finally:
            signal.alarm(0)
    return results, ""


def _lcb_grade_stdio(code: str, inputs: List[str], outputs: List[str], timeout: int) -> Tuple[List[Any], str]:
    solution = _lcb_compile(_lcb_wrap_in_function(_lcb_inline_main_block(code)), timeout)
    method = getattr(solution, "wrapped_function")
    results = []
    for test_input, expected in zip(inputs, outputs):
        signal.alarm(timeout)
        with _CapturedStdout() as captured:
            try:
                _lcb_call_with_stdin(method, test_input)
                signal.alarm(0)
            except Exception as error:
                signal.alarm(0)
                results.append(_lcb_error_code(error))
                return results, repr(error)
            finally:
                signal.alarm(0)
        if not _lcb_same_output(captured[0], expected):
            results.append(LCB_WRONG_ANSWER)
            return results, "Wrong Answer"
        results.append(True)
    return results, ""


def lcb_run_tests(tests: Dict[str, Any], code: str, timeout: int) -> Tuple[List[Any], str]:
    """Run a solution on the tests of a problem in the current process, stopping at the first failure.

    Args:
        tests: `inputs`, `outputs` and `fn_name`. Without `fn_name` the solution reads stdin and writes stdout.
        code: The solution.
        timeout: Time limit per test in seconds.

    Returns:
        The result of every executed test (True or an error code) and an error message.
    """
    signal.signal(signal.SIGALRM, _lcb_alarm_handler)
    _lcb_guard()
    signal.alarm(timeout)
    try:
        if tests.get("fn_name") is None:
            return _lcb_grade_stdio(code, tests["inputs"], tests["outputs"], timeout)
        return _lcb_grade_call_based(code, tests["inputs"], tests["outputs"], tests["fn_name"], timeout)
    except Exception as error:
        return [LCB_RUNTIME_ERROR], f"Error during testing: {error}"
    finally:
        signal.alarm(0)


def lcb_tests_path(tests_dir: str, question_id: str) -> str:
    return os.path.join(tests_dir, f"{question_id}.json.gz")


def _lcb_deadline(num_tests: int, timeout: float) -> float:
    """Wall-clock limit of one sample, as in LiveCodeBench plus time to load the tests."""
    return (timeout + 1) * num_tests + 5 + LCB_TEST_LOAD_SLACK_S


def _lcb_plain_results(results) -> List[Any]:
    fixed = []
    for value in results:
        if hasattr(value, "item"):
            value = value.item(0) if getattr(value, "ndim", 0) else value.item()
        fixed.append(value if isinstance(value, (bool, int, float)) else -4)
    return fixed


def _lcb_verdict(results: List[Any]):
    if not results:
        return False, "no_result"
    if all(value > 0 for value in results):
        return True, "pass"
    failing = next(value for value in results if not value > 0)
    if failing is False:
        return False, "wrong_answer"
    return False, LCB_ERROR_STATUS.get(int(failing), "runtime_error")


def _lcb_outcome(output: Optional[bytes], num_tests: int) -> Dict[str, Any]:
    if output is None:
        return {"passed": False, "status": "global_timeout", "results": [-1] * num_tests,
                "error_message": "global timeout"}
    try:
        reported = json.loads(output.decode())
        results = reported["results"]
    except (ValueError, KeyError, UnicodeDecodeError):
        return {"passed": False, "status": "no_result", "results": [-1] * num_tests, "error_message": "no result"}
    passed, status = _lcb_verdict(results)
    return {"passed": passed, "status": status, "results": results, "error_message": reported["error_message"]}


def _judge_lcb(samples: List[Dict[str, Any]], tests_dir: str, timeout: float, workers: int,
               mem_gb: float) -> List[Dict[str, Any]]:
    sys.set_int_max_str_digits(LCB_INT_MAX_STR_DIGITS)

    def child(job_idx: int) -> bytes:
        sample = samples[job_idx]
        _limit_resources(mem_gb)
        with gzip.open(lcb_tests_path(tests_dir, sample["question_id"]), "rt") as tests_file:
            tests = json.load(tests_file)
        results, message = lcb_run_tests(tests, sample["code"], timeout)
        message = message[:LCB_MAX_MESSAGE_CHARS]
        payload = json.dumps({"results": _lcb_plain_results(results), "error_message": message})
        if len(payload) > LCB_MAX_PAYLOAD_CHARS:
            payload = json.dumps({"results": _lcb_plain_results(results), "error_message": ""})
        return payload.encode()

    # Start the samples with the largest test files first.
    sizes = [os.path.getsize(lcb_tests_path(tests_dir, sample["question_id"])) for sample in samples]
    order = sorted(range(len(samples)), key=lambda idx: -sizes[idx])
    deadlines = [_lcb_deadline(sample["num_tests"], timeout) for sample in samples]
    outputs = _fork_all(order, child, deadlines, workers)
    return [_lcb_outcome(output, sample["num_tests"]) for output, sample in zip(outputs, samples)]


def judge_lcb(samples: List[Dict[str, Any]], tests_dir: str, timeout: float = LCB_TIMEOUT_S,
              workers: int = LCB_WORKERS, mem_gb: float = 8) -> List[Dict[str, Any]]:
    """Judge code samples against the LiveCodeBench tests.

    Each child runs all public and private tests of the problem. A sample passes only if every test passes.

    Args:
        samples: Dicts with `question_id`, `code` and `num_tests`.
        tests_dir: Directory holding `<question_id>.json.gz` test files.
        timeout: Time limit per test in seconds.
        workers: Maximum number of concurrent children.
        mem_gb: Address-space limit of a child in GiB.

    Returns:
        One dict per sample with `passed`, `status`, `results` and `error_message`.
    """
    if not samples:
        return []
    num_workers = max(1, min(workers, len(samples)))
    request = {"kind": "lcb", "samples": samples, "tests_dir": tests_dir, "timeout": timeout, "workers": num_workers,
               "mem_gb": mem_gb}
    limits = [_lcb_deadline(sample["num_tests"], timeout) for sample in samples]
    return _call_runner(request, math.ceil(sum(limits) / num_workers) + max(limits) + 60)


if __name__ == "__main__":
    runner_request = json.loads(sys.stdin.read())
    if runner_request.pop("kind") == "lcb":
        runner_results = _judge_lcb(**runner_request)
    else:
        runner_results = _run_programs(**runner_request)
    sys.stdout.write(json.dumps(runner_results) + "\n")
    sys.stdout.flush()
