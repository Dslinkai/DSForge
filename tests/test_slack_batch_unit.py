#!/usr/bin/env python3
"""Unit tests for SlackBatch L3 stub (no GPU)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

# Ensure plugin import without vllm.
import slack_batch as sb


class SlackBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["DSFORGE_SLACK_ENABLE"] = "0"
        sb.reset_for_tests()

    def test_default_off_ignores_raise(self) -> None:
        m = sb.set_tier(sb.YieldTier.SOFT, reason="test")
        self.assertEqual(m.tier, 0)
        self.assertTrue(sb.should_admit("offline"))
        self.assertTrue(any("ignored_tier" in n for n in m.notes))

    def test_enabled_soft_rejects_offline(self) -> None:
        os.environ["DSFORGE_SLACK_ENABLE"] = "1"
        sb.reset_for_tests()
        sb.set_tier(1, reason="mock_cp")
        self.assertTrue(sb.should_admit("online"))
        self.assertFalse(sb.should_admit("offline"))
        sb.set_tier(0)
        self.assertTrue(sb.should_admit("offline"))

    def test_tier2_3_still_suppress_offline(self) -> None:
        os.environ["DSFORGE_SLACK_ENABLE"] = "1"
        sb.reset_for_tests()
        for t in (2, 3):
            sb.set_tier(t)
            self.assertFalse(sb.should_admit("offline"))
            self.assertTrue(sb.should_admit("online"))

    def test_slack_score_decreases_with_online_wait(self) -> None:
        s0 = sb.compute_slack_score(0, 100)
        s1 = sb.compute_slack_score(8, 0)
        s2 = sb.compute_slack_score(16, 0)
        self.assertGreater(s0, s1)
        self.assertGreaterEqual(s1, s2)
        self.assertEqual(s0, 1.0)
        self.assertEqual(s1, 0.0)

    def test_state_roundtrip(self) -> None:
        os.environ["DSFORGE_SLACK_ENABLE"] = "1"
        sb.reset_for_tests()
        sb.set_tier(2, reason="persist")
        sb.record_admit("online")
        sb.record_reject_offline()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "slack.json"
            sb.save_state(path)
            sb.reset_for_tests()
            loaded = sb.load_state(path)
            self.assertEqual(loaded.tier, 2)
            self.assertEqual(loaded.online_admitted, 1)
            self.assertEqual(loaded.offline_rejected, 1)


if __name__ == "__main__":
    unittest.main()
