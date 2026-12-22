"""Isolated first-feasible and bounded-anytime LaCAM3 search."""

import ctypes
from dataclasses import dataclass
import hashlib
import multiprocessing
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Literal

from moe_mapf.interfaces.lacam3.inference import LacamLib


@dataclass(frozen=True)
class SolveOutcome:
    status: Literal["solved", "timeout", "exhausted"]
    path: list | None
    elapsed_sec: float
    solver_info: dict


class NativeSolveError(RuntimeError):
    """Native failure retaining the call evidence needed by fixed-set reports."""

    def __init__(self, message: str, *, elapsed_sec: float, solver_info: dict):
        super().__init__(message)
        self.elapsed_sec = elapsed_sec
        self.solver_info = solver_info


def _parse_path(text: str, *, num_agents: int) -> list:
    lines = text.splitlines()
    if not lines:
        raise ValueError("LaCAM returned an empty path")
    path = []
    for line in lines:
        if not re.fullmatch(r"(?:[0-9]+,[0-9]+\|)+", line):
            raise ValueError(f"Malformed LaCAM path record: {line!r}")
        records = line[:-1].split("|")
        if len(records) != num_agents:
            raise ValueError("LaCAM path has an unexpected agent count")
        path.append([list(map(int, record.split(",")))[::-1] for record in records])
    return path


def _source_digest_and_revision() -> tuple[str, str | None]:
    wrapper = Path(__file__).resolve().parent
    source = wrapper.parents[3] / "cpp_planners" / "lacam3"
    digest = hashlib.sha256()
    files = [wrapper / "main.cpp", wrapper / "CMakeLists.txt"]
    files.extend(sorted(path for path in source.rglob("*") if path.is_file()
                        and (path.suffix in {".cpp", ".hpp", ".h", ".cc"}
                             or path.name == "CMakeLists.txt")))
    for path in files:
        digest.update(str(path.relative_to(wrapper.parents[3])).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    try:
        revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                                  check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return digest.hexdigest(), revision


def _solver_info(lib_path: Path, seed: int, time_limit: float | None = None,
                 *, anytime: bool = False) -> dict:
    source_sha256, revision = _source_digest_and_revision()
    return {
        "seed": seed,
        "first_feasible": not anytime,
        "unlimited": not anytime,
        "anytime": anytime,
        "time_limit_sec": time_limit,
        "options": {
            "FLG_SWAP": True, "FLG_STAR": anytime, "FLG_MULTI_THREAD": True,
            "PIBT_NUM": 10, "FLG_REFINER": anytime, "REFINER_NUM": 4,
            "FLG_SCATTER": True, "SCATTER_MARGIN": 10,
            "RANDOM_INSERT_PROB1": 0.001, "RANDOM_INSERT_PROB2": 0.01,
            "FLG_RANDOM_INSERT_INIT_NODE": False, "RECURSIVE_RATE": 0.2,
            "RECURSIVE_TIME_LIMIT": 1000, "CHECKPOINTS_DURATION": 5000,
        },
        "source_revision": revision,
        "source_sha256": source_sha256,
        "library_sha256": hashlib.sha256(lib_path.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "thread_environment": {name: os.environ[name] for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS") if name in os.environ},
    }


def _run_native(map_text: str, scene_text: str, num_agents: int,
                seed: int, lib_path: Path, time_limit: float | None = None) -> SolveOutcome:
    library = LacamLib(lib_path)
    try:
        run = (library._lacam_lib.run_lacam_first_feasible if time_limit is None
               else library._lacam_lib.run_lacam_anytime)
    except AttributeError as error:
        entry = "run_lacam_first_feasible" if time_limit is None else "run_lacam_anytime"
        raise RuntimeError(f"LaCAM library lacks {entry}; rebuild the native library") from error
    argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    if time_limit is not None:
        # Assign the complete signature at once. Mutating ctypes' list leaves
        # the fifth argument on the variadic ABI path on Apple arm64.
        argtypes.append(ctypes.c_double)
    run.argtypes = argtypes
    run.restype = ctypes.c_char_p
    solver_info = _solver_info(lib_path, seed, time_limit, anytime=time_limit is not None)
    args = (map_text.encode("utf-8"), scene_text.encode("utf-8"),
            ctypes.c_int(num_agents), ctypes.c_int(seed))
    if time_limit is not None:
        args += (ctypes.c_double(time_limit),)
    started = time.perf_counter()
    result = run(*args)
    elapsed_sec = time.perf_counter() - started
    try:
        if not result:
            raise ValueError("LaCAM returned an empty native result")
        text = result.decode("utf-8")
        if text == "EXHAUSTED":
            return SolveOutcome("exhausted", None, elapsed_sec, solver_info)
        if text == "TIMEOUT":
            return SolveOutcome("timeout", None, elapsed_sec, solver_info)
        if text.startswith("ERROR"):
            raise ValueError(f"LaCAM failed: {text}")
        return SolveOutcome("solved", _parse_path(text, num_agents=num_agents), elapsed_sec, solver_info)
    except (ValueError, UnicodeError) as error:
        raise NativeSolveError(str(error), elapsed_sec=elapsed_sec,
                               solver_info=solver_info) from error


def _solve_worker(connection, map_text, scene_text, num_agents, seed, lib_path, time_limit=None):
    try:
        result = _run_native(map_text, scene_text, num_agents, seed, lib_path, time_limit)
        connection.send(("result", result))
    except NativeSolveError as error:
        connection.send(("native_error", {
            "message": str(error), "elapsed_sec": error.elapsed_sec,
            "solver_info": error.solver_info,
        }))
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def solve_anytime(map_text: str, scene_text: str, *, num_agents: int, seed: int,
                  time_limit: float, lib_path: Path) -> SolveOutcome:
    if isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)) or not (
        math.isfinite(time_limit) and time_limit > 0
    ):
        raise ValueError("time_limit must be finite and positive")
    return _solve_isolated(map_text, scene_text, num_agents=num_agents, seed=seed,
                           lib_path=lib_path, time_limit=float(time_limit))


def _solve_isolated(map_text: str, scene_text: str, *, num_agents: int,
                    seed: int, lib_path: Path, time_limit: float | None) -> SolveOutcome:
    if type(seed) is not int or not -(2**31) <= seed < 2**31:
        raise ValueError("seed must fit a native signed 32-bit integer")
    if type(num_agents) is not int or not 0 < num_agents < 2**31:
        raise ValueError("num_agents must be a positive native signed 32-bit integer")
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_solve_worker,
                            args=(sender, map_text, scene_text, num_agents, seed,
                                  Path(lib_path), time_limit))
    try:
        child.start()
        sender.close()
        while not receiver.poll(0.1):
            if not child.is_alive():
                child.join()
                if receiver.poll():
                    break
                raise RuntimeError(f"LaCAM worker exited without a result (exit code {child.exitcode})")
        try:
            kind, payload = receiver.recv()
        except EOFError as error:
            child.join()
            raise RuntimeError(f"LaCAM worker closed the pipe (exit code {child.exitcode})") from error
        # Receive before joining: a long path may exceed the pipe's buffer.
        child.join()
        if child.exitcode != 0:
            raise RuntimeError(f"LaCAM worker failed (exit code {child.exitcode})")
        if kind != "result":
            if kind == "native_error":
                raise NativeSolveError(payload["message"],
                                       elapsed_sec=payload["elapsed_sec"],
                                       solver_info=payload["solver_info"])
            raise RuntimeError(f"LaCAM worker failed: {payload}")
        return payload
    finally:
        if child.pid is not None:
            if child.is_alive():
                child.terminate()
            child.join()
        receiver.close()
        sender.close()
