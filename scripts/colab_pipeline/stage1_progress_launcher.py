#!/usr/bin/env python3
"""Progress-instrumented launcher for `job_stage1_paired_face.py` on Colab GPUs.

Wraps `job_stage1_paired_face.main(...)`, intercepts per-microstep calls to
`ink3d_stage1_trainer.compute_paired_face_loss`, and emits structured JSONL progress events
(every optimizer update for the first 30 updates and every `--log-every` updates thereafter)
both to stdout (`[stage1-progress] {...}`) and to `--progress-jsonl`.

Torch is imported lazily inside runtime hooks so importing this module stays torch-free.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_FIRST_N_UPDATES = 30
DEFAULT_LOG_EVERY = 10
DEFAULT_GRAD_ACCUM = 4


def should_log_update(
    update: int,
    *,
    first_n: int = DEFAULT_FIRST_N_UPDATES,
    every: int = DEFAULT_LOG_EVERY,
) -> bool:
    """Return True for updates 1..first_n and every `every` updates thereafter."""
    u = int(update)
    if u <= 0:
        return False
    if u <= int(first_n):
        return True
    step = max(1, int(every))
    return (u % step) == 0


def format_progress_event(
    *,
    update: int,
    elapsed_s: float,
    micro_losses: list[float],
    peak_gpu_gb: float = 0.0,
    utc: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable Stage-1 progress record matching the Colab run-log schema."""
    u = int(update)
    el = max(0.0, float(elapsed_s))
    all_finite = bool(micro_losses) and all(math.isfinite(float(v)) for v in micro_losses)
    clean_losses = [round(float(v), 5) if math.isfinite(float(v)) else None for v in micro_losses]
    return {
        "utc": utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "update": u,
        "elapsed_s": round(el, 2),
        "sec_per_update": round(el / max(1, u), 3),
        "micro_losses": clean_losses,
        "all_finite": all_finite,
        "peak_gpu_gb": round(float(peak_gpu_gb), 2),
    }


def _infer_flag_value(argv: list[str], flag: str) -> str | None:
    prefix = flag + "="
    for idx, tok in enumerate(argv):
        if tok == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if tok.startswith(prefix):
            return tok[len(prefix) :]
    return None


def _peak_gpu_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / float(1024**3)
    except Exception:  # noqa: BLE001
        return 0.0
    return 0.0


def run_with_progress(
    job_argv: list[str],
    *,
    progress_jsonl: Path | None = None,
    first_n: int = DEFAULT_FIRST_N_UPDATES,
    log_every: int = DEFAULT_LOG_EVERY,
    grad_accum: int | None = None,
) -> int:
    """Invoke `job_stage1_paired_face.main(job_argv)` with live update-level JSONL telemetry."""
    here = Path(__file__).resolve().parent
    repo_src = here.parents[1] / "src"
    for p in (str(repo_src), str(here)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import job_stage1_paired_face as job

    from vesuvius_lab import ink3d_stage1_trainer as st1

    accum_str = _infer_flag_value(job_argv, "--grad-accum")
    accum = max(1, int(grad_accum or (int(accum_str) if accum_str else DEFAULT_GRAD_ACCUM)))
    if progress_jsonl is None:
        out_dir_str = _infer_flag_value(job_argv, "--out-dir")
        base_dir = Path(out_dir_str) if out_dir_str else Path(".")
        progress_jsonl = base_dir / "stage1_progress.jsonl"
    progress_jsonl.parent.mkdir(parents=True, exist_ok=True)

    orig_loss = st1.compute_paired_face_loss
    state: dict[str, Any] = {
        "t0": None,
        "update": 0,
        "micro_losses": [],
    }

    def _wrapped_loss(*args: Any, **kwargs: Any) -> Any:
        if state["t0"] is None:
            state["t0"] = time.monotonic()
        total, metrics = orig_loss(*args, **kwargs)
        val = float(total.detach().item())
        state["micro_losses"].append(val)
        if len(state["micro_losses"]) >= accum:
            state["update"] += 1
            batch_losses = list(state["micro_losses"])
            state["micro_losses"].clear()
            if should_log_update(state["update"], first_n=first_n, every=log_every):
                event = format_progress_event(
                    update=state["update"],
                    elapsed_s=time.monotonic() - float(state["t0"]),
                    micro_losses=batch_losses,
                    peak_gpu_gb=_peak_gpu_gb(),
                )
                line = json.dumps(event)
                with progress_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                print(f"[stage1-progress] {line}", flush=True)
        return total, metrics

    st1.compute_paired_face_loss = _wrapped_loss
    try:
        return int(job.main(job_argv))
    finally:
        st1.compute_paired_face_loss = orig_loss


def parse_launcher_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(
        description="Progress-instrumented wrapper around job_stage1_paired_face.py"
    )
    ap.add_argument(
        "--progress-jsonl",
        type=Path,
        default=None,
        help="Path for JSONL update events (default: <out-dir>/stage1_progress.jsonl)",
    )
    ap.add_argument(
        "--progress-first-n",
        type=int,
        default=DEFAULT_FIRST_N_UPDATES,
        help=f"Log every update for the first N updates (default {DEFAULT_FIRST_N_UPDATES})",
    )
    ap.add_argument(
        "--progress-every",
        type=int,
        default=DEFAULT_LOG_EVERY,
        help=f"After first-n updates, log every K updates (default {DEFAULT_LOG_EVERY})",
    )
    ap.add_argument(
        "--progress-grad-accum",
        type=int,
        default=None,
        help="Override micro-steps per optimizer update (default: inferred from --grad-accum or 4)",
    )
    return ap.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    args, job_argv = parse_launcher_args(argv)
    return run_with_progress(
        job_argv,
        progress_jsonl=args.progress_jsonl,
        first_n=int(args.progress_first_n),
        log_every=int(args.progress_every),
        grad_accum=args.progress_grad_accum,
    )


if __name__ == "__main__":
    raise SystemExit(main())
