# SPDX-License-Identifier: Apache-2.0
"""Select the TG300 Push-PD producer and its optional tensor kernels."""

from vllm.logger import init_logger

from . import is_tg300_push_pd_role
from . import settings as envs

logger = init_logger(__name__)


def _kernels_requested():
    return (
        envs.VLLM_ILU_PREFILL_OPS_300
        or envs.VLLM_ILU_PREFILL_MHC_FUSE_300
        or envs.VLLM_ILU_PREFILL_ENGRAM_OPT_300
    )


def producer_enabled(config):
    # PERF registration already selected this path. PP1 and disabling all
    # optional kernels must still keep a producer out of the CQ decoder.
    if is_tg300_push_pd_role(config, role="producer"):
        return True
    if not envs.VLLM_ILU_DSV41_STANDALONE_PRODUCER or config is None:
        return False
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_model_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not is_ivcore30():
        return False
    if not is_ilu_dsv41_model_config(getattr(config, "model_config", None)):
        return False
    kv = getattr(config, "kv_transfer_config", None)
    return bool(
        kv is not None
        and getattr(kv, "is_kv_producer", False)
        and not getattr(kv, "is_kv_consumer", False)
    )


def eager_requested(config):
    return (
        envs.VLLM_ILU_EAGER_PP_EXCHANGE_IVCORE30
        and producer_enabled(config)
        and config.parallel_config.pipeline_parallel_size > 1
    )


def load_kernels(device, *, engram_only=False):
    if not engram_only and not _kernels_requested():
        return None
    try:
        from dsv41_kernels.prefill_300 import PrefillKernels
    except ImportError as exc:
        if envs.VLLM_ILU_PREFILL_OPS_300_STRICT:
            raise
        logger.warning("TG300 prefill Tensor API unavailable: %s", exc)
        return None
    return PrefillKernels.for_features(
        layer1=not engram_only and envs.VLLM_ILU_PREFILL_OPS_300,
        mhc=not engram_only and envs.VLLM_ILU_PREFILL_MHC_FUSE_300,
        engram=engram_only or envs.VLLM_ILU_PREFILL_ENGRAM_OPT_300,
        lib_dir=envs.VLLM_ILU_PREFILL_OPS_300_LIB_DIR or None,
        strict=envs.VLLM_ILU_PREFILL_OPS_300_STRICT,
        engram_ctas=envs.VLLM_ILU_PREFILL_ENGRAM_CTAS,
        device=device,
        log=logger,
    )
