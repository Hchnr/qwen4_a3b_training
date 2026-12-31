"""Relay committed training telemetry to a SwanLab Online run."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import time


def relay(stream, run, *, last_step, terminal_step, follow):
    while last_step < terminal_step:
        position = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(position)
            if not follow:
                break
            time.sleep(5)
            continue
        row = json.loads(line)
        step = row.pop("iteration")
        if type(step) is not int or step < 1:
            raise ValueError("Telemetry iteration must be a positive integer")
        if step <= last_step:
            continue
        if step != last_step + 1:
            raise ValueError(f"Telemetry jumped from iteration {last_step} to {step}")
        metrics = {
            name: value for name, value in row.items()
            if type(value) in (int, float) and math.isfinite(value)
        }
        run.log(metrics, step=step)
        last_step = step
    return last_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--once", action="store_true", help="Upload the existing rows and exit")
    parser.add_argument("--resume-id", help="Resume an existing online relay run")
    parser.add_argument("--after-step", type=int, default=0, help="Last step verified on that online run")
    args = parser.parse_args()
    if args.after_step < 0 or (args.after_step and not args.resume_id):
        parser.error("--after-step requires an existing --resume-id")
    if not (key := os.environ.pop("SWANLAB_API_KEY", None)):
        parser.error("Set SWANLAB_API_KEY in the process environment")

    os.environ["SWANLAB_API_HOST"] = "https://api.swanlab.cn"
    os.environ["SWANLAB_WEB_HOST"] = "https://swanlab.cn"
    import swanlab

    training = args.training.resolve(strict=True)
    snapshot = json.loads((training / "run_config.json").read_text())
    final_step = snapshot["settings"]["train"]["train_iters"]
    directory = training / "swanlab-online"
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "relay.lock").open("a") as lock, (training / "telemetry/steps.jsonl").open("rb") as stream:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not swanlab.login(api_key=key, relogin=True, save=False):
            raise RuntimeError("SwanLab Online authentication failed")
        del key
        with swanlab.init(
            mode="online", workspace=args.workspace, project=args.project,
            name=training.parent.name, log_dir=str(directory),
            id=args.resume_id, resume="must" if args.resume_id else None,
            settings=swanlab.Settings(interactive=False),
        ) as run:
            print(run.url, flush=True)
            last = relay(stream, run, last_step=args.after_step, terminal_step=final_step, follow=not args.once)
            print(f"SwanLab relay submitted through iteration {last}", flush=True)


if __name__ == "__main__":
    main()
