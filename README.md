<p align="left">
  <img src="icon.png" alt="Kalypso logo" width="150">
</p>
<h1>Kalypso: Relational LLM Serving</h1>

[Kalypso](https://en.wikipedia.org/wiki/Calypso_(mythology)) is a relational LLM serving system. It runs
semantic query plans (pipelines of LLM-powered filter, map, join, classify and reduce operators) inside the
serving engine as memory-aware pipelines. It reuses KV-cache state across operators to cut recomputation and
improve query completion time.

Paper: [Kalypso: Relational LLM Serving](https://arxiv.org/abs/2607.23815)

## How it works

Kalypso adds a semantic query processor inside an LLM serving engine:

- **Semantic operators.** Filter, map, join, classify and reduce, plus retrieval (ICP) and cascade (proxy model) variants.
  A query is a plan of these operators sent to the server as one request (`/v1/semantic/query`).
- **Pipelined execution.** The plan runs as stages connected by queues. Tuples flow to the next operator as soon
  as they are ready, instead of waiting for each operator to finish over the whole input.
- **KV-memory-aware admission.** A budget manager tracks how much KV-cache memory each stage's in-flight work needs.
  It moves capacity between stages so the pipeline neither overflows the cache nor starves the last stage.
- **KV-cache reuse across operators.** Shared prompt state (instructions, documents, intermediate context) is pinned
  in the engine's prefix cache and reused by downstream operators instead of being recomputed.

The engine-independent part (operators, planner, pipeline executor, budget manager) is the same on both backends.
Each backend adds a thin interface layer: the HTTP endpoints, the engine executor, and KV-cache pinning in the
engine's cache manager.

## Repository layout

This repository holds two Kalypso backends as git submodules:

| Backend | Submodule | Repository | Built on | Kalypso code |
|---|---|---|---|---|
| **vLLM** (default) | [`vllm/`](./vllm) | [kalypso-vllm](https://github.com/goodluck-hojae/kalypso-vllm) | [vLLM](https://github.com/vllm-project/vllm) [`v0.32.0`](https://github.com/vllm-project/vllm/tree/v0.32.0) | [`vllm/vllm/kalypso`](https://github.com/goodluck-hojae/kalypso-vllm/tree/main/vllm/kalypso) |
| **SGLang** | [`sglang/`](./sglang) | [kalypso-sglang](https://github.com/goodluck-hojae/kalypso-sglang) | [SGLang](https://github.com/sgl-project/sglang) (commit [`f25bb8a1e3`](https://github.com/sgl-project/sglang/tree/f25bb8a1e3)) | [`sglang/python/sglang/kalypso`](https://github.com/goodluck-hojae/kalypso-sglang/tree/main/python/sglang/kalypso) |

Use the vLLM backend unless you specifically need SGLang. The paper's results use it.

## Getting started

Clone with both backends:

```bash
git clone --recursive https://github.com/goodluck-hojae/kalypso.git
cd kalypso
```

If you already cloned without `--recursive`, run `git submodule update --init`.

Pick one backend and install it from source into its own environment. Each backend replaces the upstream engine
package (`vllm` or `sglang`).

### vLLM backend (default)

```bash
cd vllm
pip install -U pip setuptools wheel ninja cmake packaging
pip install -r requirements/build/cuda.txt
pip install -r requirements/common.txt
pip install -e . --no-build-isolation

VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --port 8003
```

### SGLang backend

```bash
cd sglang
pip install -e "python"

python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.3-70B-Instruct \
  --tp 4 \
  --port 8003
```

Kalypso is enabled by default on SGLang. `KALYPSO_ENABLE=0` turns it off.

See each backend's README for full options, the ICP retrieval service and the cascade (proxy) model setup.

## Running a query

Benchmark clients send a semantic query plan to `/v1/semantic/query`. The same clients work against either backend:

```bash
# vLLM backend
python vllm/vllm/kalypso/benchmark/client_medec_filter_map_map.py --port 8003

# SGLang backend
python sglang/python/sglang/kalypso/benchmark/client_medec_filter_map_map.py --port 8003
```

Included workloads:

| Workload | Pipeline |
|---|---|
| MEDEC | filter → map → map |
| ContractNLI | filter → join → map, multi-stage, top-k |
| BioDEX | map with ICP retrieval |
| FEVER (FacTool) | map → ICP / search → filter |

Each client also has a `_blocking` variant that runs operators one after another, as a baseline.
The full benchmark datasets are on
[Google Drive](https://drive.google.com/drive/u/0/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd).
See the paper for the experiment setup.

## Citation

If you use Kalypso, please cite our [paper](https://arxiv.org/abs/2607.23815):

```bibtex
@misc{son2026kalypsorelationalllmserving,
      title={Kalypso: Relational LLM Serving},
      author={Hojae Son and Md Ashraful Islam and Huy Gia Cao and Hui Guan and Marco Serafini},
      year={2026},
      eprint={2607.23815},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2607.23815},
}
```

## Contact

- Hojae Son <hojaeson@umass.edu>
- Md Ashraful Islam <mdashrafulis@umass.edu>
- Huy Gia Cao <hcao@umass.edu>
- Hui Guan <huiguan@cs.umass.edu>
- Marco Serafini <marco@cs.umass.edu>
