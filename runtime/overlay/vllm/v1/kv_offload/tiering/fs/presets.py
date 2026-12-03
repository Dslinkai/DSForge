# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ThermaKV / DSForge B3 config presets (single source of truth for scripts).

Default vLLM serve remains B0-like (no offload). Callers opt into B3 via
``build_thermakv_b3_kv_transfer_config`` → ``--kv-transfer-config``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def build_thermakv_b3_extra_config(
    *,
    root_dir: str,
    cpu_bytes: int = 10 * (1 << 30),
    enable_fs: bool = True,
    sync_load_budget_bytes: int = 0,
    block_size: int = 16,
    eviction_policy: str = "lru",
    cache_policy_module_path: str | None = None,
    require_warm_fs: bool = False,
    n_read_threads: int = 32,
    n_write_threads: int = 16,
) -> dict[str, Any]:
    """Build ``kv_connector_extra_config`` for OffloadingConnector + Tiering.

    Matches historical ``wc/scripts/serve_b3.sh`` defaults: LRU primary,
    optional FS secondary, sync budget 0.
    """
    secondary_tiers: list[dict[str, Any]] = []
    if enable_fs:
        if not root_dir:
            raise ValueError("root_dir is required when enable_fs=True")
        fs_tier: dict[str, Any] = {
            "type": "fs",
            "root_dir": root_dir,
            "n_read_threads": n_read_threads,
            "n_write_threads": n_write_threads,
        }
        if require_warm_fs:
            fs_tier["require_warm_fs"] = True
        secondary_tiers.append(fs_tier)

    extra: dict[str, Any] = {
        "spec_name": "TieringOffloadingSpec",
        "cpu_bytes_to_use": int(cpu_bytes),
        "block_size": int(block_size),
        "eviction_policy": eviction_policy,
        "sync_load_budget_bytes": int(sync_load_budget_bytes),
        "secondary_tiers": secondary_tiers,
    }
    if cache_policy_module_path:
        extra["cache_policy_module_path"] = cache_policy_module_path
    return extra


def build_thermakv_b3_kv_transfer_config(
    *,
    root_dir: str,
    cpu_bytes: int = 10 * (1 << 30),
    enable_fs: bool = True,
    sync_load_budget_bytes: int = 0,
    block_size: int = 16,
    eviction_policy: str = "lru",
    cache_policy_module_path: str | None = None,
    require_warm_fs: bool = False,
    n_read_threads: int = 32,
    n_write_threads: int = 16,
    kv_role: str = "kv_both",
) -> dict[str, Any]:
    """Full ``--kv-transfer-config`` object for B3 (Offload+LRU+optional FS)."""
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": kv_role,
        "kv_connector_extra_config": build_thermakv_b3_extra_config(
            root_dir=root_dir,
            cpu_bytes=cpu_bytes,
            enable_fs=enable_fs,
            sync_load_budget_bytes=sync_load_budget_bytes,
            block_size=block_size,
            eviction_policy=eviction_policy,
            cache_policy_module_path=cache_policy_module_path,
            require_warm_fs=require_warm_fs,
            n_read_threads=n_read_threads,
            n_write_threads=n_write_threads,
        ),
    }


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Print ThermaKV B3 kv-transfer-config JSON")
    p.add_argument("--root-dir", required=True)
    p.add_argument("--cpu-bytes", type=int, default=10 * (1 << 30))
    p.add_argument("--enable-fs", type=int, choices=(0, 1), default=1)
    p.add_argument("--sync-load-budget-bytes", type=int, default=0)
    p.add_argument("--require-warm-fs", type=int, choices=(0, 1), default=0)
    p.add_argument("--block-size", type=int, default=16)
    args = p.parse_args(argv)
    cfg = build_thermakv_b3_kv_transfer_config(
        root_dir=args.root_dir,
        cpu_bytes=args.cpu_bytes,
        enable_fs=bool(args.enable_fs),
        sync_load_budget_bytes=args.sync_load_budget_bytes,
        require_warm_fs=bool(args.require_warm_fs),
        block_size=args.block_size,
    )
    json.dump(cfg, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
