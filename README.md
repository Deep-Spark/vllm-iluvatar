# vLLM Iluvatar Plugin

![vLLM × Iluvatar CoreX](docs/assets/logos/vllm-iluvatar.png)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.31.0-green)](https://github.com/vllm-project/vllm)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

vLLM Iluvatar is a hardware plugin that enables [vLLM](https://github.com/vllm-project/vllm)
inference and serving on Iluvatar CoreX GPUs. It adds platform integration,
`ixformer`-backed communication and IR operators, selected `torch.ops._C`
compatibility bindings, model and quantization support, runtime patches, and
NIXL KV-transfer connectors — without modifying the upstream vLLM source tree.
The plugin is loaded automatically by vLLM after installation.

## Requirements

- Linux with an Iluvatar CoreX GPU and a matching driver and SDK.
- Python 3.10 or newer, CMake, and Ninja.
- A compatible CoreX software environment:

| Component | Version |
| --- | --- |
| vLLM | `>=0.31.0,<0.32.0` |
| CoreX runtime and driver | `>=5.0.0` |
| CoreX PyTorch | `>=2.10.0` |
| ixformer | `>=0.7.0` |

Install the matching CoreX PyTorch, Triton, ixformer, and vLLM packages before
building this plugin. CoreX-specific packages are supplied separately and are
not included as Git submodules or installed from public PyPI by this project.

## Installation

From the repository root, select your GPU architecture and build the wheel:

```bash
# Use the architecture of your GPU, for example ivcore11 or ivcore30.
export COREX_ARCH=ivcore11
bash build_vllm_iluvatar.sh
bash install_vllm_iluvatar.sh
```

`_C.so` contains CUDA kernels, so it must be compiled for the ivcore
architecture of the machine it will run on. When `COREX_ARCH` is not set,
`setup.py` falls back to `ivcore11`; a wrong-arch extension loads without error
but returns wrong values (degenerate text, no crash), so set it explicitly.

Verify the native extension and platform registration:

```bash
python3 -c "import torch; import vllm_iluvatar._C; from vllm.platforms import current_platform; print(current_platform)"
```

The output should identify the Iluvatar platform. For editable installation,
see the [development guide](docs/guides/7-how-to-set-up-the-dev-environment.md).

## Quick Start

Start an OpenAI-compatible server with a model supported by your CoreX environment:

```bash
vllm serve /path/to/model --port 8000
```

Send a request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/path/to/model","messages":[{"role":"user","content":"Hello!"}]}'
```

For NIXL KV transfer, use vLLM's `--kv-transfer-config` option to select
`IluNixlConnector`, `IluNixlPullConnector`, or `IluNixlPushConnector`,
depending on the deployment topology.

## Build a runtime image (Docker)

The repository ships a multi-stage `Dockerfile` that builds the whole stack from
source: it clones and compiles ixinfer, ixformer, and vLLM at the commits pinned
in the Dockerfile build args, builds this plugin from the checked-out source, and
produces a runnable CoreX runtime image (SDK + torch / triton + source-built
`libcuinfer` + the three wheels).

```bash
# Needs SSH access to the source repositories for the pinned clones.
bash scripts/build_image.sh
```

The default repository is `aiac-llmfp/vllm-iluvatar`. The tag uses the version
from `version.json`, followed by `dev.<12-character commit>`, the environment,
CPU and GPU architectures, and the Beijing build date. Set `RC_NUMBER=2` for
an `rc2` candidate. See [the image build guide](docker/README.md) for overrides.
The CoreX driver is deliberately **not**
baked into the image; install it inside the (privileged) container before
serving — see the comments at the top of the `Dockerfile`.

## Documentation

The documentation is a MkDocs project (`mkdocs.yaml`) published through Read the Docs.

- [User guide](docs/getting_started/quickstart.md) — installation, quick start, models, and release notes
- [Plugin design](docs/design/0-iluvatar-plugin-design.md)
- [Development and review](AGENTS.md) — [guides](docs/guides/index.md) and [PR preparation](docs/guides/9-how-to-prepare-and-review-a-pull-request.md)
- [Model integration](docs/guides/2-how-to-quickly-adapt-a-community-model.md)
- [Quantization](docs/guides/8-how-to-use-iluvatar-runtime-quant-via-additional-config.md)
- [Distributed inference](docs/guides/5-how-to-use-dp-ep.md)
- [Changelog](changelog.md)

For general serving options and API usage, see the [vLLM documentation](https://docs.vllm.ai/).

## License

This project is licensed under the [Apache License 2.0](LICENSE).
