#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

Shared config path helpers for extras visualization scripts. Imported by other extras modules.
"""


from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_config_path(config_arg: str) -> str:
    """Resolve config path when cwd is not the repo root."""
    if os.path.isabs(config_arg) and os.path.isfile(config_arg):
        return config_arg
    root = repo_root()
    candidates: List[Path] = [
        root / config_arg,
        root / "config_files" / config_arg,
        Path(config_arg).resolve(),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(
        f"Config not found: {config_arg}. Tried: " + ", ".join(str(c) for c in candidates)
    )


def load_config(config_arg: str) -> Dict[str, Any]:
    path = resolve_config_path(config_arg)
    with open(path, "r") as f:
        return json.load(f)


def get_plane_projection_params(cfg: Dict[str, Any]) -> Tuple[int, int, list]:
    """
    num_planes and grid_size: prefer model (architecture) when present, else data.
    bounds_zyx always from data.
    """
    data = cfg.get("data") or {}
    model = cfg.get("model") or {}
    np_m, np_d = model.get("num_planes"), data.get("num_planes")
    gs_m, gs_d = model.get("grid_size"), data.get("grid_size")
    if np_m is None and np_d is None:
        raise KeyError("num_planes missing in config (expected under model or data)")
    if gs_m is None and gs_d is None:
        raise KeyError("grid_size missing in config (expected under model or data)")
    num_planes = int(np_m if np_m is not None else np_d)
    grid_size = int(gs_m if gs_m is not None else gs_d)
    bounds_zyx = data["bounds_zyx"]
    return num_planes, grid_size, bounds_zyx


def params_suffix(num_planes: int, grid_size: int) -> str:
    """Filename segment: (numplanes)_(res)."""
    return f"{num_planes}_{grid_size}"


def default_visualisation_output_dir(script_subdir: str) -> Path:
    """Separate folder per script under outputs/visualisation/<script_subdir>."""
    d = repo_root() / "outputs" / "visualisation" / script_subdir
    d.mkdir(parents=True, exist_ok=True)
    return d
