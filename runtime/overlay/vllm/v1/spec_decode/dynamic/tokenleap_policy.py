# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSForge TokenLeap engine policy: adaptive speculative depth K.

Default-off. When enabled, chooses K from a batch-size schedule and nudges it
with a rolling draft-acceptance EMA. High batch / low accept → shrink toward 0
(leave EAGLE under load). Does not switch proposers (ngram↔EAGLE stays external).
"""

from __future__ import annotations

import os
from typing import Any

from vllm.logger import init_logger
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

logger = init_logger(__name__)

# Inclusive ranges; K capped later by num_speculative_tokens.
_DEFAULT_SCHEDULE: list[tuple[int, int, int]] = [
    (1, 4, 3),
    (5, 16, 2),
    (17, 32, 1),
    (33, 4096, 0),
]


def tokenleap_dynamic_k_enabled(additional_config: Any) -> bool:
    extra = additional_config if isinstance(additional_config, dict) else {}
    if bool(extra.get("dsforge_tokenleap_dynamic_k")):
        return True
    return os.environ.get("DSFORGE_TOKENLEAP_DYNAMIC_K", "0") == "1"


def default_tokenleap_schedule(
    num_speculative_tokens: int,
) -> list[tuple[int, int, int]]:
    """Batch-size → K schedule used when policy is on and none is configured."""
    k = max(0, int(num_speculative_tokens))
    return [(a, b, min(sk, k)) for a, b, sk in _DEFAULT_SCHEDULE]


def maybe_inject_tokenleap_schedule(speculative_config: Any, additional_config: Any) -> None:
    """If policy env is on and no schedule is set, install the default table.

    Must run at VllmConfig init so worker CUDA-graph capture sees dynamic SD.
    """
    if speculative_config is None:
        return
    if not tokenleap_dynamic_k_enabled(additional_config):
        return
    if speculative_config.num_speculative_tokens_per_batch_size is not None:
        return
    n = int(speculative_config.num_speculative_tokens or 0)
    if n <= 0:
        return
    speculative_config.num_speculative_tokens_per_batch_size = (
        default_tokenleap_schedule(n)
    )
    logger.info(
        "DSForge tokenleap-dynamic-k: injected default "
        "num_speculative_tokens_per_batch_size=%s",
        speculative_config.num_speculative_tokens_per_batch_size,
    )


class TokenLeapDynamicKPolicy:
    """Batch-size schedule + accept-rate bias for speculative K."""

    def __init__(
        self,
        max_num_seqs: int,
        num_spec_tokens: int,
        schedule_lookup: list[int] | None = None,
        accept_lo: float = 0.35,
        accept_hi: float = 0.65,
        ema_alpha: float = 0.2,
    ) -> None:
        self.num_spec_tokens = max(0, int(num_spec_tokens))
        self.accept_lo = accept_lo
        self.accept_hi = accept_hi
        self.ema_alpha = ema_alpha
        self.accept_ema: float | None = None
        self.k_bias = 0
        self.last_k = self.num_spec_tokens
        self.observe_count = 0
        self.shrink_events = 0

        if schedule_lookup is not None:
            self.lookup = schedule_lookup
        else:
            # Cap schedule K values by configured max.
            capped = [
                (a, b, min(k, self.num_spec_tokens)) for a, b, k in _DEFAULT_SCHEDULE
            ]
            self.lookup = build_dynamic_sd_schedule_lookup(
                capped,
                vllm_max_batch_size=max(1, max_num_seqs),
                vllm_num_speculative_tokens=max(1, self.num_spec_tokens),
            )

        logger.info(
            "DSForge tokenleap-dynamic-k enabled "
            "(max_K=%d accept_lo=%.2f accept_hi=%.2f); default-off elsewhere.",
            self.num_spec_tokens,
            self.accept_lo,
            self.accept_hi,
        )

    def k_for_batch(self, batch_size: int) -> int:
        if self.num_spec_tokens <= 0 or batch_size <= 0:
            return 0
        idx = min(batch_size, len(self.lookup) - 1)
        base = self.lookup[idx] if idx > 0 else self.num_spec_tokens
        k = max(0, min(self.num_spec_tokens, base + self.k_bias))
        if k < self.last_k:
            self.shrink_events += 1
            if self.shrink_events <= 8 or self.shrink_events % 64 == 0:
                logger.info(
                    "tokenleap-dynamic-k shrink batch=%d base=%d bias=%d -> K=%d "
                    "(accept_ema=%s events=%d)",
                    batch_size,
                    base,
                    self.k_bias,
                    k,
                    f"{self.accept_ema:.3f}" if self.accept_ema is not None else "n/a",
                    self.shrink_events,
                )
        self.last_k = k
        return k

    def observe(self, num_draft_tokens: int, num_accepted_tokens: int) -> None:
        if num_draft_tokens <= 0:
            return
        rate = max(0.0, min(1.0, num_accepted_tokens / num_draft_tokens))
        if self.accept_ema is None:
            self.accept_ema = rate
        else:
            a = self.ema_alpha
            self.accept_ema = a * rate + (1.0 - a) * self.accept_ema
        self.observe_count += 1
        # Nudge bias slowly so we don't thrash CUDA-graph shapes every step.
        if self.observe_count % 8 != 0:
            return
        if self.accept_ema < self.accept_lo and self.k_bias > -self.num_spec_tokens:
            self.k_bias -= 1
        elif self.accept_ema > self.accept_hi and self.k_bias < 0:
            self.k_bias += 1
