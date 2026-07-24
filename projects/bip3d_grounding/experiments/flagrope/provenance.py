# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Content hashes and managed-run provenance for the ScanNet6 pilot."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib

__all__ = [
    "canonical_sha256",
    "file_sha256",
    "load_managed_run",
    "load_toml",
    "tree_sha256",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tree_sha256(root: Path) -> str:
    if not root.is_dir():
        raise RuntimeError(f"checkpoint directory is missing: {root}")
    entries = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise RuntimeError(f"checkpoint tree contains a symlink: {path}")
        if path.is_file():
            entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
            )
    if not entries:
        raise RuntimeError(f"checkpoint directory is empty: {root}")
    return canonical_sha256(entries)


def load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing managed run evidence: {path}")
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_managed_run(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise ValueError(f"managed run path must be a directory: {run_dir}")
    manifest = load_toml(run_dir / "run.toml")
    status = load_toml(run_dir / "status.toml")
    result_path = run_dir / "metrics" / "result.json"
    if not result_path.is_file():
        raise ValueError(f"missing managed run result: {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    run_id = manifest.get("run_id")
    if manifest.get("owner") != "robo-orchard-lab":
        raise ValueError("aggregation accepts robo-orchard-lab runs only")
    if not run_id or status.get("run_id") != run_id:
        raise ValueError("managed run manifest and status IDs do not match")
    if result.get("managed_run_id") != run_id:
        raise ValueError("managed run manifest and result IDs do not match")
    git = manifest.get("git", {})
    comparison = manifest.get("comparison", {})
    commit = git.get("commit")
    if comparison.get("robo_orchard_lab_commit") != commit:
        raise ValueError("managed run source commit evidence does not match")
    if result.get("source_commit") != commit:
        raise ValueError("managed run result source commit does not match")
    if result.get("source_dirty") is not git.get("dirty"):
        raise ValueError("managed run result dirty state does not match")
    return {
        "run_dir": run_dir,
        "manifest": manifest,
        "status": status,
        "result": result,
    }
