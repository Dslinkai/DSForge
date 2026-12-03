#!/usr/bin/env python3
"""Unit tests for ThermaKV FS readiness probe (no GPU)."""

from __future__ import annotations

import os
import tempfile
import unittest

from vllm.v1.kv_offload.tiering.fs.presets import (
    build_thermakv_b3_extra_config,
    build_thermakv_b3_kv_transfer_config,
)
from vllm.v1.kv_offload.tiering.fs.readiness import (
    format_fs_readiness_log,
    probe_fs_tier_readiness,
)


class TestFsReadiness(unittest.TestCase):
    def test_disabled_empty_root(self) -> None:
        info = probe_fs_tier_readiness("")
        self.assertEqual(info["status"], "disabled")

    def test_cold_missing_dir(self) -> None:
        info = probe_fs_tier_readiness("/tmp/dsforge_fs_readiness_missing_xyz")
        self.assertEqual(info["status"], "cold")
        self.assertEqual(info["files_sampled"], 0)

    def test_cold_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            info = probe_fs_tier_readiness(d)
            self.assertEqual(info["status"], "cold")
            self.assertEqual(info["files_sampled"], 0)

    def test_warm_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "a", "b")
            os.makedirs(sub)
            for i in range(5):
                path = os.path.join(sub, f"{i}.bin")
                with open(path, "wb") as f:
                    f.write(b"x" * 10)
            # ignore non-bin
            with open(os.path.join(sub, "config.json"), "w") as f:
                f.write("{}")
            info = probe_fs_tier_readiness(d, sample_limit=3)
            self.assertEqual(info["status"], "warm")
            self.assertEqual(info["files_sampled"], 3)
            self.assertTrue(info["capped"])
            self.assertEqual(info["bytes_sampled"], 30)
            line = format_fs_readiness_log(info)
            self.assertIn("ThermaKV FS readiness:", line)
            self.assertIn("status=warm", line)

    def test_b3_preset_shape(self) -> None:
        cfg = build_thermakv_b3_kv_transfer_config(
            root_dir="/tmp/kv", require_warm_fs=True
        )
        self.assertEqual(cfg["kv_connector"], "OffloadingConnector")
        extra = cfg["kv_connector_extra_config"]
        self.assertEqual(extra["spec_name"], "TieringOffloadingSpec")
        self.assertEqual(extra["sync_load_budget_bytes"], 0)
        self.assertEqual(extra["eviction_policy"], "lru")
        tier = extra["secondary_tiers"][0]
        self.assertEqual(tier["type"], "fs")
        self.assertTrue(tier["require_warm_fs"])
        cpu_only = build_thermakv_b3_extra_config(root_dir="/tmp/kv", enable_fs=False)
        self.assertEqual(cpu_only["secondary_tiers"], [])


if __name__ == "__main__":
    unittest.main()
