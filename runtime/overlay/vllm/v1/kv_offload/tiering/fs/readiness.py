# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cheap FS secondary-tier cold/warm probe for ThermaKV observability.

Full walks of large shared roots (100k+ ``.bin`` files) are avoided: we stop
after ``sample_limit`` block files. Status is ``warm`` iff at least one ``.bin``
exists under ``root_dir``.
"""

from __future__ import annotations

import os
from typing import Any


def probe_fs_tier_readiness(
    root_dir: str,
    *,
    sample_limit: int = 256,
) -> dict[str, Any]:
    """Return readiness for an FS KV offload ``root_dir``.

    Keys:
        status: ``disabled`` | ``cold`` | ``warm``
        root_dir: normalized path (may be empty)
        files_sampled: number of ``.bin`` files counted (≤ sample_limit)
        bytes_sampled: sum of sizes for those files
        capped: True if the walk stopped early at sample_limit
    """
    if not root_dir:
        return {
            "status": "disabled",
            "root_dir": "",
            "files_sampled": 0,
            "bytes_sampled": 0,
            "capped": False,
        }

    root = os.path.abspath(root_dir)
    if not os.path.isdir(root):
        return {
            "status": "cold",
            "root_dir": root,
            "files_sampled": 0,
            "bytes_sampled": 0,
            "capped": False,
        }

    files_sampled = 0
    bytes_sampled = 0
    capped = False
    limit = max(1, int(sample_limit))

    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if not name.endswith(".bin"):
                continue
            path = os.path.join(dirpath, name)
            try:
                bytes_sampled += os.path.getsize(path)
            except OSError:
                continue
            files_sampled += 1
            if files_sampled >= limit:
                capped = True
                break
        if capped:
            break

    status = "warm" if files_sampled > 0 else "cold"
    return {
        "status": status,
        "root_dir": root,
        "files_sampled": files_sampled,
        "bytes_sampled": bytes_sampled,
        "capped": capped,
    }


def format_fs_readiness_log(info: dict[str, Any], *, tier_type: str = "fs") -> str:
    """Single stable line for operators / experiment ``rg``."""
    return (
        "ThermaKV FS readiness: "
        f"status={info.get('status')} "
        f"tier={tier_type} "
        f"root_dir={info.get('root_dir')!s} "
        f"files_sampled={info.get('files_sampled')} "
        f"bytes_sampled={info.get('bytes_sampled')} "
        f"capped={info.get('capped')}"
    )
