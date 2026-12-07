"""Step5 native embedding/router integration without changing shared vLLM APIs."""

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from vllm_iluvatar.ilu_util.arch import is_ivcore30


class Step5GateLinear(GateLinear):
    def __init__(self, *args, compact_weights=False, **kwargs):
        if not isinstance(compact_weights, bool):
            raise TypeError("Step5 compact_router_weights must be a boolean")
        super().__init__(*args, **kwargs)
        self.register_buffer("_prepared_router_weight", None, persistent=False)
        self.register_buffer("_prepared_router_weight_nt", None, persistent=False)
        self._native_weights_ready = False
        self._compact_weights = compact_weights
        self._router_weight_compacted = False
        if compact_weights:
            loader = self.weight.weight_loader

            def load_router_weight(param, loaded_weight, *args, **kwargs):
                if self._router_weight_compacted:
                    raise RuntimeError(
                        "Reloading a compact Step5 router requires a fresh model"
                    )
                return loader(param, loaded_weight, *args, **kwargs)

            self.weight.weight_loader = load_router_weight

    def prepare_native_weights(self):
        if getattr(self, "_router_weight_compacted", False):
            return
        if not self.is_unquantized or self.bias is not None:
            raise ValueError(
                "Step5 native router requires unquantized bias-free weights"
            )
        prepared_nt = self.weight.bfloat16().contiguous()
        if torch.equal(prepared_nt.float(), self.weight):
            self._prepared_router_weight = (
                prepared_nt.t().contiguous()
                if all(dim % 32 == 0 for dim in prepared_nt.shape)
                else None
            )
            self._prepared_router_weight_nt = (
                prepared_nt
                if prepared_nt.shape[1] == 4096 and prepared_nt.shape[0] % 16 == 0
                else None
            )
            if (
                getattr(self, "_compact_weights", False)
                and self.weight.dtype == torch.float32
                and self.out_dtype == torch.float32
                and self._prepared_router_weight_nt is not None
            ):
                # The equality check above proves that every FP32 value can
                # be recovered exactly. Keep both existing GPU compute layouts;
                # only remove their redundant FP32 master allocation.
                self.weight.data = self._prepared_router_weight_nt
                self._router_weight_compacted = True
        else:
            self._prepared_router_weight = None
            self._prepared_router_weight_nt = None
        self._native_weights_ready = True

    def forward(self, x):
        if not x.is_cuda:
            if self._router_weight_compacted:
                return self._return(
                    torch.nn.functional.linear(x.float(), self.weight.float())
                )
            return super().forward(x)
        if not self._native_weights_ready:
            raise RuntimeError("Step5 router weights must be prepared during loading")
        if (
            is_ivcore30()
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape[0] <= 64
            and self._prepared_router_weight_nt is not None
        ):
            from ixformer.inference.functions import gemv_bf16_bf16_fp32

            output = gemv_bf16_bf16_fp32(
                x, self._prepared_router_weight_nt, backend="ixformer_native"
            )
            return self._return(output)

        if self._prepared_router_weight_nt is not None and not is_ivcore30():
            from ixformer.inference.functions import gemm_bf16_bf16_fp32

            # ivcore11 native NN returns non-finite values for this router
            # shape. TN matches the fp32 reference. ixmm is ivcore30-only.
            output = gemm_bf16_bf16_fp32(
                x,
                self._prepared_router_weight_nt,
                format="TN",
                backend="ixformer_native",
            )
        elif self._prepared_router_weight is not None:
            from ixformer.inference.functions import gemm_bf16_bf16_fp32

            backend = "ixmm" if is_ivcore30() else "ixinfer"
            output = gemm_bf16_bf16_fp32(
                x, self._prepared_router_weight, format="NN", backend=backend
            )
        else:
            # Keep original FP32 weights when conversion would lose precision.
            output = torch.nn.functional.linear(x.float(), self.weight.float())
        return self._return(output)


class Step5VocabParallelEmbedding(VocabParallelEmbedding):
    def forward(self, input_ids):
        if not input_ids.is_cuda:
            return super().forward(input_ids)
        from ixformer.inference.functions.ops.miscs.vocab_parallel_embedding import (
            vocab_parallel_embedding,
        )

        shard = self.shard_indices
        local = vocab_parallel_embedding(
            input_ids.reshape(-1),
            self.weight,
            shard.org_vocab_start_index,
            shard.org_vocab_end_index,
            shard.num_org_vocab_padding,
            shard.added_vocab_start_index,
            shard.added_vocab_end_index,
            backend="ixformer_native",
        )
        local = local.view(*input_ids.shape, self.embedding_dim)
        if self.tp_size == 1:
            return local
        if self.parallel_group is not None:
            return self.parallel_group.all_reduce(local)
        return tensor_model_parallel_all_reduce(local)
