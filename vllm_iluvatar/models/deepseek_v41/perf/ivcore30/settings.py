# SPDX-License-Identifier: Apache-2.0
"""Install only when the existing PERF registration was selected."""

from vllm import envs

from vllm_iluvatar.envs import _bool_reader, _int_reader, _str_reader

_READERS = {
    "VLLM_ILU_DSV41_EP8_RELAY_PROFILE": _str_reader(
        "VLLM_ILU_DSV41_EP8_RELAY_PROFILE",
        "auto",
        valid=("auto", "off", "vote6", "vote6-front"),
    ),
    "VLLM_ILU_DSV41_EP8_RELAY_MAX_ROWS": _int_reader(
        "VLLM_ILU_DSV41_EP8_RELAY_MAX_ROWS", 192, minimum=192
    ),
    "VLLM_ILU_DSV41_EP16_DISP_MAX_TOK": _int_reader(
        "VLLM_ILU_DSV41_EP16_DISP_MAX_TOK", 16, minimum=1
    ),
    "VLLM_ILU_DSV41_EP16_OWNER_MAX_TOK": _int_reader(
        "VLLM_ILU_DSV41_EP16_OWNER_MAX_TOK", 48, minimum=1
    ),
    "VLLM_ILU_DSV41_EP_SWAP": _bool_reader("VLLM_ILU_DSV41_EP_SWAP", None),
    "VLLM_ILU_DSV41_SWA_REUSE": _bool_reader("VLLM_ILU_DSV41_SWA_REUSE", "1"),
    "VLLM_ILU_DSV41_DECODE_DIRECT_TOPK": _bool_reader(
        "VLLM_ILU_DSV41_DECODE_DIRECT_TOPK", "1"
    ),
    "VLLM_ILU_DSV41_STEADY_DRAFT": _bool_reader("VLLM_ILU_DSV41_STEADY_DRAFT", "1"),
    "VLLM_ILU_DSV41_EP16_DRAFT_VOCAB": _bool_reader(
        "VLLM_ILU_DSV41_EP16_DRAFT_VOCAB", "0"
    ),
    "VLLM_ILU_DSV41_EXTENDED_INDEXER": _bool_reader("VLLM_ILU_DSV41_EXTENDED_INDEXER"),
    "VLLM_ILU_DSV41_PREFILL_ADAPTIVE_GEMM": _bool_reader(
        "VLLM_ILU_DSV41_PREFILL_ADAPTIVE_GEMM", "0"
    ),
    "VLLM_ILU_W4A8_PREFILL_W2_V2": _bool_reader("VLLM_ILU_W4A8_PREFILL_W2_V2"),
    "DSV41_SERIAL_ENGRAM": _bool_reader("DSV41_SERIAL_ENGRAM"),
    "DSV41_FORCE_COLLECTIVE_EP": _bool_reader("DSV41_FORCE_COLLECTIVE_EP"),
    "VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS": _int_reader(
        "VLLM_ILU_DSV41_EPLB_EXTRA_SLOTS", None
    ),
    "VLLM_ILU_DSV41_ALLOW_MTP3": _bool_reader("VLLM_ILU_DSV41_ALLOW_MTP3", "0"),
    "VLLM_ILU_DSV41_EP_P2P": _bool_reader("VLLM_ILU_DSV41_EP_P2P", None),
    "VLLM_ILU_DSV41_PD_DSPARK_FLEX_K": _bool_reader(
        "VLLM_ILU_DSV41_PD_DSPARK_FLEX_K", "1"
    ),
    "VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30": _bool_reader(
        "VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30", "0"
    ),
    "VLLM_ILU_PREFILL_OPS_300": _bool_reader("VLLM_ILU_PREFILL_OPS_300", "0"),
    "VLLM_ILU_PREFILL_OPS_300_STRICT": _bool_reader(
        "VLLM_ILU_PREFILL_OPS_300_STRICT", "0"
    ),
    "VLLM_ILU_PREFILL_MHC_FUSE_300": _bool_reader("VLLM_ILU_PREFILL_MHC_FUSE_300", "0"),
    "VLLM_ILU_PREFILL_ENGRAM_OPT_300": _bool_reader(
        "VLLM_ILU_PREFILL_ENGRAM_OPT_300", "0"
    ),
    "VLLM_ILU_PREFILL_ENGRAM_CTAS": _int_reader(
        "VLLM_ILU_PREFILL_ENGRAM_CTAS", 48, minimum=2
    ),
    "VLLM_ILU_PREFILL_OPS_300_LIB_DIR": _str_reader(
        "VLLM_ILU_PREFILL_OPS_300_LIB_DIR", ""
    ),
    "VLLM_ILU_DSV41_STANDALONE_PRODUCER": _bool_reader(
        "VLLM_ILU_DSV41_STANDALONE_PRODUCER", "0"
    ),
}


def register():
    envs.environment_variables.update(_READERS)


def __getattr__(name):
    if name not in _READERS:
        raise AttributeError(name)
    if name in envs.environment_variables:
        return getattr(envs, name)
    return _READERS[name]()
