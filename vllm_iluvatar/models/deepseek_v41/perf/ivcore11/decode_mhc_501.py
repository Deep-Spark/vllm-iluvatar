# SPDX-License-Identifier: Apache-2.0
"""Target-Decode-only mHC path backed by ``dsv41_kernels.ivcore11.mhc``.

Imported lazily ONLY when ``should_bind_decode_mhc_501`` or
``should_bind_decode_mhc_501_model`` returns True (``VLLM_ILU_DSV41_DECODE_MHC_OPT=1``
on BI150 ``kv_consumer`` TP1xDP16 / TP2xDP8 EP16 DeepSeek-V4.1 target backbone).
Prefill (64), vision, and DSpark draft never import this module.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
from pathlib import Path

import torch
from dsv41_kernels.ivcore11 import mhc as dsv41_mhc

from . import mhc as baseline_mhc
from .config import _IGNORED_MHC_SCOPES

_TARGET_HC_MULT = 4
_TARGET_HIDDEN_SIZE = 5120


def _mapped_dsv41_so_info() -> tuple[str | None, str | None]:
    try:
        maps = Path("/proc/self/maps").read_text()
    except OSError:
        return None, None
    for line in maps.splitlines():
        if "libdsv41_ivcore11.so" in line:
            parts = line.split()
            if len(parts) >= 6:
                so_path = parts[-1]
                try:
                    digest = hashlib.sha256(Path(so_path).read_bytes()).hexdigest()
                except OSError:
                    digest = None
                return so_path, digest
    return None, None


class _MhcAttestRecorder:
    """Opt-in attestation recorder enabled ONLY when VLLM_ILU_DSV41_DECODE_MHC_ATTEST_DIR is set."""

    def __init__(self, attest_dir: Path, vllm_config) -> None:
        self.attest_dir = attest_dir
        self.attest_dir.mkdir(parents=True, exist_ok=True)
        self.pid = os.getpid()
        self.role = getattr(
            getattr(vllm_config, "kv_transfer_config", None), "kv_role", None
        )
        self.rank: int | None = None
        self.dp_rank: int | None = None
        self.tp_rank: int | None = None
        self.ep_rank: int | None = None
        self.bound_scopes: list[str] = []
        self.bound_layers: list[int] = []
        self.so_path, self.so_sha256 = _mapped_dsv41_so_info()
        self.counts: dict[str, int] = {
            "hc_pre": 0,
            "hc_post": 0,
            "hc_post_partials": 0,
            "hc_post_with_sqrsum": 0,
            "allreduce_hc_post_partials": 0,
            "allreduce_hc_post_with_sqrsum": 0,
            "hc_pre_mixes_plain": 0,
            "hc_pre_mixes_sqrsum": 0,
            "fallback": 0,
            "capturing_hits": 0,
            "eager_hits": 0,
        }
        self.seen_tokens: set[int] = set()
        self._total_hits = 0
        atexit.register(self.flush)

    def _resolve_rank(self) -> int | None:
        if self.rank is not None:
            return self.rank
        try:
            from vllm.distributed import get_dp_group, get_ep_group, get_tp_group

            dp = get_dp_group()
            tp = get_tp_group()
            ep = get_ep_group()
            if dp is not None:
                self.dp_rank = int(dp.rank_in_group)
            if tp is not None:
                self.tp_rank = int(tp.rank_in_group)
            if ep is not None:
                self.ep_rank = int(ep.rank_in_group)
                self.rank = self.ep_rank
            elif self.dp_rank is not None:
                self.rank = self.dp_rank
        except Exception:
            pass
        return self.rank

    def register_scope(self, scope: str, layer_id: int | None) -> None:
        if scope and scope not in self.bound_scopes:
            self.bound_scopes.append(scope)
        if layer_id is not None and layer_id not in self.bound_layers:
            self.bound_layers.append(layer_id)
            self.bound_layers.sort()
        self.flush()

    def record(self, op_name: str, num_tokens: int) -> None:
        self.counts[op_name] = self.counts.get(op_name, 0) + 1
        if torch.cuda.is_current_stream_capturing():
            self.counts["capturing_hits"] += 1
        else:
            self.counts["eager_hits"] += 1
        if len(self.seen_tokens) < 64:
            self.seen_tokens.add(int(num_tokens))
        self._total_hits += 1
        if self._total_hits in (1, 10, 80) or (self._total_hits % 500 == 0):
            self.flush()

    def flush(self) -> None:
        try:
            rank = self._resolve_rank()
            if self.so_path is None:
                self.so_path, self.so_sha256 = _mapped_dsv41_so_info()
            fname = (
                f"rank-{rank:02d}-pid-{self.pid}.json"
                if rank is not None
                else f"pid-{self.pid}.json"
            )
            payload = {
                "pid": self.pid,
                "rank": rank,
                "dp_rank": self.dp_rank,
                "tp_rank": self.tp_rank,
                "ep_rank": self.ep_rank,
                "role": self.role,
                "module_file": __file__,
                "dsv41_mhc_file": getattr(dsv41_mhc, "__file__", None),
                "libdsv41_ivcore11_path": self.so_path,
                "libdsv41_ivcore11_sha256": self.so_sha256,
                "bound_layer_count": len(self.bound_layers),
                "bound_layers": self.bound_layers,
                "bound_scopes": self.bound_scopes,
                "ignored_scopes": list(_IGNORED_MHC_SCOPES),
                "counts": self.counts,
                "seen_tokens": sorted(self.seen_tokens),
            }
            dst = self.attest_dir / fname
            tmp = self.attest_dir / f".{fname}.tmp"
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(dst)
        except Exception:
            pass


class DecodeMhc501Ops:
    """Drop-in mHC dispatch object backed by ``dsv41_kernels.ivcore11.mhc`` for target Decode."""

    def __init__(self, attest: _MhcAttestRecorder | None = None) -> None:
        self._attest = attest

    @staticmethod
    def _is_target_residual(t: torch.Tensor) -> bool:
        return (
            t.is_cuda
            and t.dtype == torch.bfloat16
            and t.ndim == 3
            and t.shape[1] == _TARGET_HC_MULT
            and t.shape[2] == _TARGET_HIDDEN_SIZE
        )

    def hc_pre(self, x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        if not (
            self._is_target_residual(x)
            and pre_mix.is_cuda
            and pre_mix.dtype == torch.float32
        ):
            if self._attest is not None:
                self._attest.record("fallback", x.shape[0] if x.ndim >= 1 else 0)
            return baseline_mhc.hc_pre(x, pre_mix)
        if self._attest is not None:
            self._attest.record("hc_pre", x.shape[0])
        return dsv41_mhc.collapse(x.contiguous(), pre_mix.contiguous())

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        if not (
            self._is_target_residual(residual)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and post.is_cuda
            and post.dtype == torch.float32
            and comb.is_cuda
            and comb.dtype == torch.float32
        ):
            if self._attest is not None:
                self._attest.record(
                    "fallback", residual.shape[0] if residual.ndim >= 1 else 0
                )
            return baseline_mhc.hc_post(x, residual, post, comb)
        if self._attest is not None:
            self._attest.record("hc_post", residual.shape[0])
        return dsv41_mhc.post(
            x.contiguous(),
            residual.contiguous(),
            post.contiguous(),
            comb.contiguous(),
        )

    def hc_post_with_sqrsum(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not (
            self._is_target_residual(residual)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and post.is_cuda
            and post.dtype == torch.float32
            and comb.is_cuda
            and comb.dtype == torch.float32
        ):
            if self._attest is not None:
                self._attest.record(
                    "fallback", residual.shape[0] if residual.ndim >= 1 else 0
                )
            return baseline_mhc.hc_post_with_sqrsum(x, residual, post, comb)
        if self._attest is not None:
            self._attest.record("hc_post_with_sqrsum", residual.shape[0])
        return dsv41_mhc.post_with_sqrsum(
            x.contiguous(),
            residual.contiguous(),
            post.contiguous(),
            comb.contiguous(),
        )

    def hc_post_sqrsum(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not (
            self._is_target_residual(residual)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and post.is_cuda
            and post.dtype == torch.float32
            and comb.is_cuda
            and comb.dtype == torch.float32
        ):
            if self._attest is not None:
                self._attest.record(
                    "fallback", residual.shape[0] if residual.ndim >= 1 else 0
                )
            return baseline_mhc.hc_post_sqrsum(x, residual, post, comb)
        if residual.shape[0] <= 16:
            if self._attest is not None:
                self._attest.record("hc_post_partials", residual.shape[0])
            return dsv41_mhc.post_partials(
                x.contiguous(),
                residual.contiguous(),
                post.contiguous(),
                comb.contiguous(),
            )
        if self._attest is not None:
            self._attest.record("hc_post_with_sqrsum", residual.shape[0])
        return dsv41_mhc.post_with_sqrsum(
            x.contiguous(),
            residual.contiguous(),
            post.contiguous(),
            comb.contiguous(),
        )

    def hc_pre_mixes(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_mix_in: torch.Tensor,
        norm_eps: float,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
        post_mult: float = 2.0,
        hc_fn_io: torch.Tensor | None = None,
        sqrsum: torch.Tensor | None = None,
        layer_norm_weight: torch.Tensor | None = None,
        layer_norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fn = hc_fn if hc_fn_io is None else hc_fn_io
        if not (
            self._is_target_residual(x)
            and hc_mult == _TARGET_HC_MULT
            and fn.is_cuda
            and fn.dtype == torch.bfloat16
            and hc_scale.is_cuda
            and hc_scale.dtype == torch.float32
            and hc_base.is_cuda
            and hc_base.dtype == torch.float32
            and pre_mix_in.is_cuda
            and pre_mix_in.dtype == torch.float32
            and (
                layer_norm_weight is None
                or (
                    layer_norm_weight.is_cuda
                    and layer_norm_weight.dtype == torch.bfloat16
                )
            )
        ):
            if self._attest is not None:
                self._attest.record("fallback", x.shape[0] if x.ndim >= 1 else 0)
            return baseline_mhc.hc_pre_mixes(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                pre_mix_in,
                norm_eps,
                hc_mult,
                sinkhorn_iters,
                hc_eps,
                post_mult=post_mult,
                hc_fn_io=hc_fn_io,
                sqrsum=sqrsum,
                layer_norm_weight=layer_norm_weight,
                layer_norm_eps=layer_norm_eps,
            )

        if sqrsum is None:
            assert layer_norm_weight is None
            if self._attest is not None:
                self._attest.record("hc_pre_mixes_plain", x.shape[0])
            post, comb, layer_input, pre_out = dsv41_mhc.pre(
                x.contiguous(),
                fn.contiguous(),
                hc_scale.contiguous(),
                hc_base.contiguous(),
                norm_eps,
                hc_eps,
                hc_eps,
                post_mult,
                sinkhorn_iters,
                pre_mix_in.contiguous(),
            )
        else:
            if self._attest is not None:
                self._attest.record("hc_pre_mixes_sqrsum", x.shape[0])
            post, comb, layer_input, pre_out = dsv41_mhc.pre_with_sqrsum(
                x.contiguous(),
                fn.contiguous(),
                hc_scale.contiguous(),
                hc_base.contiguous(),
                sqrsum.contiguous(),
                norm_eps,
                hc_eps,
                hc_eps,
                post_mult,
                sinkhorn_iters,
                pre_mix_in.contiguous(),
                layer_norm_weight.contiguous()
                if layer_norm_weight is not None
                else None,
                layer_norm_eps,
            )
        return post.squeeze(-1), comb, layer_input, pre_out

    def allreduce_hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        group=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not (
            self._is_target_residual(residual)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[0] == residual.shape[0]
            and x.shape[1] == _TARGET_HIDDEN_SIZE
            and post.is_cuda
            and post.dtype == torch.float32
            and comb.is_cuda
            and comb.dtype == torch.float32
        ):
            if self._attest is not None:
                self._attest.record(
                    "fallback", residual.shape[0] if residual.ndim >= 1 else 0
                )
            return baseline_mhc.allreduce_hc_post(x, residual, post, comb, group=group)

        from vllm.distributed import parallel_state as ps

        tp = ps._TP
        if tp is not None and (group is None or group is tp.device_group):
            if isinstance(x.shape[0], int) and x.shape[0] == 0:
                x_red = x.contiguous()
            else:
                x_red = tp.all_reduce(x.contiguous())
        else:
            import ixformer.distributed as ixfd
            from ixformer.distributed._distributed import _check_group

            x_red = x.clone(memory_format=torch.contiguous_format)
            if x_red.shape[0] > 0:
                ixfd.all_reduce(x_red, group=_check_group(group), async_op=True)

        if residual.shape[0] <= 16:
            if self._attest is not None:
                self._attest.record("allreduce_hc_post_partials", residual.shape[0])
            return dsv41_mhc.post_partials(
                x_red,
                residual.contiguous(),
                post.contiguous(),
                comb.contiguous(),
            )
        if self._attest is not None:
            self._attest.record("allreduce_hc_post_with_sqrsum", residual.shape[0])
        return dsv41_mhc.post_with_sqrsum(
            x_red,
            residual.contiguous(),
            post.contiguous(),
            comb.contiguous(),
        )


_SINGLETON: DecodeMhc501Ops | None = None


def get_decode_mhc_501_ops(
    *,
    vllm_config=None,
    scope: str = "",
    layer_id: int | None = None,
) -> DecodeMhc501Ops:
    global _SINGLETON
    if _SINGLETON is None:
        attest_env = os.environ.get("VLLM_ILU_DSV41_DECODE_MHC_ATTEST_DIR", "").strip()
        attest = (
            _MhcAttestRecorder(Path(attest_env), vllm_config) if attest_env else None
        )
        _SINGLETON = DecodeMhc501Ops(attest=attest)
    if _SINGLETON._attest is not None:
        _SINGLETON._attest.register_scope(scope, layer_id)
    return _SINGLETON
