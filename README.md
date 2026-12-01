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

The engine-independent part (operators, planner, pipeline executor, budget manager) is one Python package,
[`kalypso/`](./kalypso), shared by both backends. Each backend adds a thin adapter: the HTTP endpoints, the engine
executor, and KV-cache pinning in the engine's cache manager. The contract between them is
[`kalypso/engine.py`](./kalypso/engine.py).

## Repository layout

This repository holds the Kalypso core and two engine backends as git submodules:

| Component | Path | Built on | Kalypso code |
|---|---|---|---|
| **Core** | [`kalypso/`](./kalypso) | engine-independent | [`kalypso/`](./kalypso) |
| **vLLM** (default) | [`engines/vllm/`](https://github.com/goodluck-hojae/kalypso-vllm/tree/modularize) | [vLLM](https://github.com/vllm-project/vllm) [`v0.32.0`](https://github.com/vllm-project/vllm/tree/v0.32.0) | adapter: [`vllm/kalypso`](https://github.com/goodluck-hojae/kalypso-vllm/tree/modularize/vllm/kalypso) |
| **SGLang** | [`engines/sglang/`](https://github.com/goodluck-hojae/kalypso-sglang/tree/modularize) | [SGLang](https://github.com/sgl-project/sglang) (commit [`f25bb8a1e3`](https://github.com/sgl-project/sglang/tree/f25bb8a1e3)) | adapter: [`python/sglang/kalypso`](https://github.com/goodluck-hojae/kalypso-sglang/tree/modularize/python/sglang/kalypso) |

Use the vLLM backend unless you specifically need SGLang. The paper's results use it.

## Getting started

Clone with both backends:

```bash
git clone --recursive https://github.com/goodluck-hojae/kalypso.git
cd kalypso
```

If you already cloned without `--recursive`, run `git submodule update --init`.

Install the core, then one backend, into the same environment:

```bash
pip install -e .                 # Kalypso core (`import kalypso`)
pip install -e engines/vllm      # or: pip install -e engines/sglang/python
```

See the [vLLM backend README](https://github.com/goodluck-hojae/kalypso-vllm#readme)
or the [SGLang backend README](https://github.com/goodluck-hojae/kalypso-sglang#readme) for installation, serving and benchmark instructions.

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
