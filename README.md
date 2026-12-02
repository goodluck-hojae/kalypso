<p align="left">
  <img src="icon.png" alt="Kalypso logo" width="150">
</p>
<h1>Kalypso: Relational LLM Serving</h1>

[Kalypso](https://en.wikipedia.org/wiki/Calypso_(mythology)) is a relational LLM serving system. It runs
semantic query plans (pipelines of LLM-powered filter, map, join, classify and reduce operators) inside the
serving engine as memory-aware pipelines. It reuses KV-cache state across operators to cut recomputation and
improve query completion time.

Paper: [Kalypso: Relational LLM Serving](https://arxiv.org/abs/2607.23815)

## LLM Engines

Kalypso supports two LLM engines as git submodules:

| Backend | Submodule | Built on | Kalypso code |
|---|---|---|---|
| **vLLM** (default) | [`engines/vllm/`](https://github.com/goodluck-hojae/kalypso-vllm/tree/modularize) | [vLLM](https://github.com/vllm-project/vllm) [`v0.32.0`](https://github.com/vllm-project/vllm/tree/v0.32.0) | [`vllm/kalypso`](https://github.com/goodluck-hojae/kalypso-vllm/tree/modularize/vllm/kalypso) (interface) |
| **SGLang** | [`engines/sglang/`](https://github.com/goodluck-hojae/kalypso-sglang/tree/modularize) | [SGLang](https://github.com/sgl-project/sglang) (commit [`f25bb8a1e3`](https://github.com/sgl-project/sglang/tree/f25bb8a1e3)) | [`python/sglang/kalypso`](https://github.com/goodluck-hojae/kalypso-sglang/tree/modularize/python/sglang/kalypso) (interface) |

The engine-independent Kalypso core is the [`kalypso/`](./kalypso) package in this repository; both engines use it.

## Getting started

Clone with both backends:

```bash
git clone --recursive https://github.com/goodluck-hojae/kalypso.git
cd kalypso
```

If you already cloned without `--recursive`, run `git submodule update --init`.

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
