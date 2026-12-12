# SPDX-License-Identifier: Apache-2.0
"""Select the TG300 Push-PD producer and its optional tensor kernels."""

from vllm.logger import init_logger

from vllm_iluvatar import envs

from . import is_tg300_push_pd_role

logger = init_logger(__name__)


def _kernels_requested():
    return (
        envs.VLLM_ILU_PREFILL_OPS_300
        or envs.VLLM_ILU_PREFILL_MHC_FUSE_300
        or envs.VLLM_ILU_PREFILL_ENGRAM_OPT_300
    )


def producer_enabled(config):
    eager = (
        config.parallel_config.pipeline_parallel_size > 1
        and envs.VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30
    )
    return bool(
        (eager or _kernels_requested())
        and is_tg300_push_pd_role(config, role="producer")
    )


def load_kernels(device):
    if not _kernels_requested():
        return None
    try:
        from dsv41_kernels.prefill_300 import PrefillKernels
    except ImportError as exc:
        if envs.VLLM_ILU_PREFILL_OPS_300_STRICT:
            raise
        logger.warning("TG300 prefill Tensor API unavailable: %s", exc)
        return None
    return PrefillKernels.for_features(
        layer1=envs.VLLM_ILU_PREFILL_OPS_300,
        mhc=envs.VLLM_ILU_PREFILL_MHC_FUSE_300,
        engram=envs.VLLM_ILU_PREFILL_ENGRAM_OPT_300,
        lib_dir=envs.VLLM_ILU_PREFILL_OPS_300_LIB_DIR or None,
        strict=envs.VLLM_ILU_PREFILL_OPS_300_STRICT,
        engram_ctas=envs.VLLM_ILU_PREFILL_ENGRAM_CTAS,
        device=device,
        log=logger,
    )
