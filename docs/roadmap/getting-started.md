# Getting started

## Prerequisites

- A GPU machine with a working CUDA stack
- Python env able to install [vLLM](https://github.com/vllm-project/vllm)
- This repository checked out

## Apply DSForge onto vLLM `v0.33.0`

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm && git checkout v0.33.0
# install vLLM into your venv as usual

export DSFORGE_VLLM_ROOT=/path/to/vllm
/path/to/DSForge/runtime/apply.sh
pip install -e "$DSFORGE_VLLM_ROOT"   # if you use an editable install
export PYTHONPATH=/path/to/DSForge/plugins:${PYTHONPATH}
```

## Serve recipes

```bash
cd /path/to/DSForge
export DSFORGE_MODEL=Qwen/Qwen2.5-14B-Instruct
export DSFORGE_GPU=0
export DSFORGE_PORT=8014

./scripts/serve_b0.sh                 # baseline + prefix caching
# ./scripts/serve_b3.sh               # offload + FS secondary tier
# ./scripts/serve_b0_ngram_copy.sh    # ngram for repetitive prompts
```

See [`../experiments/scorecard.md`](../experiments/scorecard.md) for which recipes actually helped in lab measurements.
