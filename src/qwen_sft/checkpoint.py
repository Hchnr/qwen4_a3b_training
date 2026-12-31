"""Durable completion markers for synchronous native model and loader saves."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


_MARKER = re.compile(r"iteration-([0-9]{7,})\.json\Z")
_HASH_LIMIT = 8 * 1024 * 1024


@dataclass(frozen=True)
class Completion:
    iteration: int
    model_directory: Path
    rank_states: dict[int, Path]


def _relative(root: Path, path: Path) -> str:
    relative = path.resolve(strict=True).relative_to(root)
    if not relative.parts:
        raise ValueError("checkpoint artifacts must be inside the run root")
    return relative.as_posix()


def _inventory_entry(root: Path, path: Path, *, require_hash: bool = False) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"checkpoint artifact must be a regular file: {path}")
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"empty checkpoint artifact: {path}")
    entry = {"path": _relative(root, path), "size": size}
    if require_hash or size <= _HASH_LIMIT:
        with path.open("rb") as stream:
            entry["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return entry


def _model_inventory(root: Path, directory: Path) -> list[dict]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"missing native checkpoint directory: {directory}")
    inventory = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"native checkpoints require regular artifacts: {path}")
        if not path.is_dir():
            # DCP metadata contains the tensor/storage mapping. It can exceed
            # the normal small-file hash threshold even for valid models.
            inventory.append(_inventory_entry(root, path, require_hash=path.name == ".metadata"))
    if not inventory:
        raise ValueError(f"native checkpoint directory is empty: {directory}")
    return inventory


def _atomic_publish(path: Path, data: bytes) -> None:
    temporary = None
    linked_here = False
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, path)
            linked_here = True
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise ValueError(f"checkpoint metadata already exists with different contents: {path}") from None
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        # A failed directory fsync must not leave a new marker that appears
        # committed. Never remove an identical marker created by an earlier
        # successful save or a concurrently replaced inode.
        if linked_here and temporary is not None:
            try:
                source = temporary.stat()
                try:
                    destination = path.lstat()
                except FileNotFoundError:
                    destination = None
                if destination is not None and (destination.st_dev, destination.st_ino) == (source.st_dev, source.st_ino):
                    path.unlink()
                    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
            except OSError as cleanup_error:
                raise RuntimeError(f"checkpoint marker cleanup failed after publication error: {path}") from cleanup_error
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_completion(
    run: Path,
    iteration: int,
    *,
    model_directory: Path,
    rank_states: Mapping[int, Path],
    dp_size: int,
) -> Completion:
    """Publish after the native save returns on every distributed participant."""
    if type(iteration) is not int or iteration < 1:
        raise ValueError("saved iteration must be a positive integer")
    if type(dp_size) is not int or dp_size < 1 or set(rank_states) != set(range(dp_size)):
        raise ValueError("cannot mark complete without every expected DP rank state")
    root = Path(run).resolve(strict=True)
    model_directory = Path(model_directory)
    model_path = _relative(root, model_directory)
    native_name = f"iter_{iteration:07d}"
    if model_directory.name != native_name:
        raise ValueError(f"native checkpoint directory must be {native_name}")
    inventory = _model_inventory(root, model_directory)
    rank_files = {}
    for rank, path in sorted(rank_states.items()):
        state = _inventory_entry(root, Path(path), require_hash=True)
        if native_name not in Path(state["path"]).parts[:-1]:
            raise ValueError(f"loader state for rank {rank} must belong to iteration {iteration}")
        rank_files[str(rank)] = state
    if len({entry["path"] for entry in rank_files.values()}) != dp_size:
        raise ValueError("each DP rank must have its own loader state artifact")
    payload = {
        "schema": 1,
        "iteration": iteration,
        "dp_size": dp_size,
        "model_directory": model_path,
        "model_files": inventory,
        "rank_states": rank_files,
    }
    marker_directory = root / "completed"
    marker_directory.mkdir(exist_ok=True)
    _relative(root, marker_directory)
    # Construct the returned object before publishing, so an ordinary local
    # failure cannot occur after a new completion marker becomes visible.
    completion = Completion(iteration, root / model_path,
                            {int(rank): root / entry["path"] for rank, entry in rank_files.items()})
    _atomic_publish(
        marker_directory / f"iteration-{iteration:07d}.json",
        (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode(),
    )
    return completion


def load_completion(run: Path, iteration: int | None = None, *, expected_dp_size: int | None = None) -> Completion:
    """Find a marked iteration independently of the mutable native tracker."""
    root = Path(run).resolve(strict=True)
    marker_directory = root / "completed"
    if iteration is None:
        markers = [int(match[1]) for path in marker_directory.glob("iteration-*.json") if (match := _MARKER.fullmatch(path.name))]
        if not markers:
            raise ValueError(f"no complete checkpoint in {root}")
        iteration = max(markers)
    if type(iteration) is not int or iteration < 1:
        raise ValueError("saved iteration must be a positive integer")
    marker = marker_directory / f"iteration-{iteration:07d}.json"
    if not marker.is_file():
        raise ValueError(f"checkpoint iteration {iteration} has no completion marker")
    _relative(root, marker)
    data = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1 or data.get("iteration") != iteration:
        raise ValueError(f"invalid completion marker for iteration {iteration}")
    dp_size = data.get("dp_size")
    saved_ranks = data.get("rank_states")
    if type(dp_size) is not int or dp_size < 1 or (expected_dp_size is not None and expected_dp_size != dp_size):
        raise ValueError("completion marker DP size differs from current topology")
    if not isinstance(saved_ranks, dict) or set(saved_ranks) != {str(rank) for rank in range(dp_size)}:
        raise ValueError("completion marker is missing DP rank states")
    saved_model_dir = data.get("model_directory")
    if not isinstance(saved_model_dir, str):
        raise ValueError("completion marker is missing its native model directory")
    directory = root / saved_model_dir
    if _relative(root, directory) != saved_model_dir or directory.name != f"iter_{iteration:07d}":
        raise ValueError("invalid native model directory in completion marker")
    saved_model_files = data.get("model_files")
    if isinstance(saved_model_files, list):
        for entry in saved_model_files:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                continue
            if Path(entry["path"]).name == ".metadata":
                digest = entry.get("sha256")
                if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                    raise ValueError("unverified checkpoint: DCP .metadata SHA-256 is missing or invalid in completion marker")
    if _model_inventory(root, directory) != saved_model_files:
        raise ValueError(f"native model artifacts differ from completion marker for iteration {iteration}")
    rank_states = {}
    for rank, entry in saved_ranks.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"invalid artifact entry for DP rank {rank}")
        path = root / entry["path"]
        if _inventory_entry(root, path, require_hash=True) != entry:
            raise ValueError(f"loader state for DP rank {rank} differs from completion marker")
        rank_states[int(rank)] = path
    if len(set(rank_states.values())) != dp_size:
        raise ValueError("completion marker refers to reused loader state files")
    return Completion(iteration, directory, rank_states)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prune_checkpoints(
    run: Path, iteration: int, *, keep_last: int, keep_every: int | None = None,
) -> tuple[int, ...]:
    """Retire older complete checkpoints after the writer commits a newer one."""
    if type(keep_last) is not int or keep_last < 1 or (
        keep_every is not None and (type(keep_every) is not int or keep_every < 1)
    ):
        raise ValueError("invalid checkpoint retention policy")
    root = Path(run).resolve(strict=True)
    markers = root / "completed"
    staging = markers / ".pruning"
    model_root, loader_root, resume_root = root / "checkpoints", root / "dataloader", root / ".resume"
    for directory in (model_root, loader_root, resume_root, markers, staging):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"unsafe checkpoint retention directory: {directory}")

    current = load_completion(root, iteration)
    current_model = model_root / f"iter_{iteration:07d}"
    tracker = model_root / "latest_checkpointed_iteration.txt"
    if current.model_directory != current_model or tracker.is_symlink() or (
        tracker.read_text(encoding="utf-8").strip() != str(iteration)
    ):
        raise ValueError("checkpoint retention requires the native tracker to name the new completion")
    latest_state = model_root / "latest_train_state.pt"
    if latest_state.exists() or latest_state.is_symlink():
        tracked = _inventory_entry(root, latest_state, require_hash=True)
        committed = _inventory_entry(root, current_model / "train_state.pt", require_hash=True)
        if tracked["sha256"] != committed["sha256"]:
            raise ValueError("checkpoint retention requires the latest native train state to match the completion")

    def marked_iterations(directory: Path) -> dict[int, Path]:
        found = {}
        for path in directory.glob("iteration-*.json"):
            match = _MARKER.fullmatch(path.name)
            if match is None:
                continue
            step = int(match[1])
            if step < 1 or path.name != f"iteration-{step:07d}.json" or path.is_symlink() or not path.is_file():
                raise ValueError(f"unsafe checkpoint retention marker: {path}")
            found[step] = path
        return found

    completed = marked_iterations(markers)
    pending = marked_iterations(staging)
    if max(completed) != iteration or completed.keys() & pending.keys():
        raise ValueError("conflicting checkpoint retention state")
    regular = sorted(step for step in completed if keep_every is None or step % keep_every)
    retiring = regular[:-keep_last]
    for step, marker in sorted(pending.items()) + [(step, completed[step]) for step in retiring]:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if step >= iteration or (keep_every is not None and step % keep_every == 0) or (
            not isinstance(data, dict) or data.get("schema") != 1 or data.get("iteration") != step
            or data.get("model_directory") != f"checkpoints/iter_{step:07d}"
        ):
            raise ValueError(f"invalid checkpoint retirement marker: {marker}")
        name = f"iter_{step:07d}"
        if any((directory / name).is_symlink() for directory in (model_root, loader_root, resume_root)):
            raise ValueError(f"checkpoint retention refuses linked iteration directories: {name}")

    if retiring:
        staging.mkdir(exist_ok=True)
        for step in retiring:
            marker = completed[step]
            pending[step] = staging / marker.name
            marker.rename(pending[step])
    if pending:
        # Make a checkpoint invisible to resume before deleting any of its files.
        # The staged marker lets the next save finish an interrupted removal.
        _sync_directory(staging)
        _sync_directory(markers)
    for step, marker in sorted(pending.items()):
        name = f"iter_{step:07d}"
        for directory in (model_root, loader_root, resume_root):
            path = directory / name
            if path.exists():
                shutil.rmtree(path)
            if directory.is_dir():
                _sync_directory(directory)
        marker.unlink()
        _sync_directory(staging)
    return tuple(sorted(pending))


def prepare_resume_checkpoint(run: Path, completion: Completion) -> Path:
    """Expose the completed iteration to Megatron without its mutable save trackers."""
    root = Path(run).resolve(strict=True)
    model_directory = completion.model_directory
    name = f"iter_{completion.iteration:07d}"
    if model_directory.name != name or model_directory.is_symlink() or not model_directory.is_dir():
        raise ValueError(f"invalid completed checkpoint directory: {model_directory}")
    _relative(root, model_directory)

    view = root / ".resume" / name
    for directory in (view.parent, view):
        directory.mkdir(exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"invalid checkpoint resume view directory: {directory}")

    for link, target in (
        (view / name, model_directory),
        (view / "latest_train_state.pt", model_directory / "train_state.pt"),
    ):
        # Native checkpoints carry train_state.pt. A legacy checkpoint can
        # still be selected through the numeric text tracker below.
        if not target.exists():
            if link.exists() or link.is_symlink():
                raise ValueError(f"unexpected checkpoint resume view entry: {link}")
            continue
        expected = Path(os.path.relpath(target, link.parent))
        try:
            link.symlink_to(expected, target_is_directory=target.is_dir())
        except FileExistsError:
            if not link.is_symlink() or link.readlink() != expected:
                raise ValueError(f"unexpected checkpoint resume view entry: {link}") from None

    # Megatron consults latest_train_state.pt first, even when ckpt_step is set.
    # The view points that tracker at the per-iteration sidecar.
    _atomic_publish(view / "latest_checkpointed_iteration.txt", f"{completion.iteration}\n".encode())
    allowed = {name, "latest_train_state.pt", "latest_checkpointed_iteration.txt"}
    # Other ranks can be publishing the same tracker concurrently.
    if any(path.name not in allowed and not path.name.startswith(".partial-") for path in view.iterdir()):
        raise ValueError(f"unexpected files in checkpoint resume view: {view}")
    return view


def truncate_trace(path: Path, iteration: int, *, expected_slots: int | None = None) -> None:
    """Discard the speculative trace tail after loading a complete checkpoint."""
    if type(iteration) is not int or iteration < 0:
        raise ValueError("trace truncation requires a nonnegative iteration")
    path = Path(path)
    if not path.exists() and not expected_slots:
        return
    temporary = None
    kept = 0
    try:
        with path.open("rb") as source, tempfile.NamedTemporaryFile(dir=path.parent, prefix=".trace-", delete=False) as target:
            temporary = Path(target.name)
            for line in source:
                try:
                    record = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if line.endswith(b"\n") or expected_slots is None or kept != expected_slots:
                        raise ValueError(f"invalid trace record at the committed boundary of {path}") from None
                    break
                saved_iteration = record.get("iteration") if isinstance(record, dict) else None
                if type(saved_iteration) is not int or saved_iteration < 1:
                    raise ValueError(f"invalid iteration in {path}")
                if saved_iteration > iteration:
                    continue
                if record.get("global_id") != kept:
                    raise ValueError(f"missing or duplicate committed global slot {kept} in {path}")
                target.write(line.rstrip(b"\n") + b"\n")
                kept += 1
            if expected_slots is not None and kept != expected_slots:
                raise ValueError(f"expected {expected_slots} committed slots in {path}, found {kept}")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
