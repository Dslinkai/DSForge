# Third-party notices

DSForge is a thin distribution / plugin layer. Runtime depends on upstream projects:

| Component | Role | License (typical) | Notes |
|-----------|------|-------------------|-------|
| [vLLM](https://github.com/vllm-project/vllm) | Inference engine | Apache-2.0 | Patches target tag **v0.33.0** |
| [LMCache](https://github.com/LMCache/LMCache) | Optional KV sharing / MP | Apache-2.0 | Used via connectors when installed |
| [NIXL](https://github.com/ai-dynamo/nixl) | Optional PD KV transfer | Apache-2.0 | Optional; PD scripts |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | Optional KV store / transfer | Apache-2.0 | Connectivity smoke only in our lab |
| PyTorch / CUDA / FlashInfer | Backend stack | Respective licenses | Follow vLLM install matrix |

Modified vLLM files in `runtime/patches/` remain subject to the Apache-2.0 license of the vLLM project. New overlay files under `runtime/overlay/` and out-of-tree code under `plugins/` / `scripts/` are released under the same Apache-2.0 terms as this repository unless a file header says otherwise.

When redistributing a binary that embeds vLLM, include vLLM’s `LICENSE` and any required NOTICE files from that project.
