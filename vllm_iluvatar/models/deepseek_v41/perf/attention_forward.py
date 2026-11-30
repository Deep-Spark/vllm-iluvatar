# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_iluvatar.models.deepseek_v41.attention import (
    _DBG_TOPK,
    AttentionMetadata,
    CompressedFamilySelection,
    IluDeepseekV4FlashMLAMetadata,
    IluDeepseekV41Attention,
    QueryActivation,
    _dbg_topk,
    cast,
    envs,
    get_forward_context,
    get_kv_transfer_group,
    has_kv_transfer_group,
    ixfops,
    ixfshared,
    logger,
    torch,
)

if TYPE_CHECKING:
    from ixformer.inference.functions.models.deepseek_v41.mla_sparse.float.quantized_sparse_mla import (
        GroupedInt8AttentionOutput,
    )
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

from .indexer import run_cq_indexer


def _quantized_fp8_query(attn, q):
    source = getattr(attn, "_prefill_q_source", None)
    start = 0
    ready = False
    if source is not None:
        base, count, row_bytes = source
        offset = q.data_ptr() - base
        ready = (
            offset >= 0
            and offset % row_bytes == 0
            and q.is_contiguous()
            and q.stride(0) * q.element_size() == row_bytes
            and offset // row_bytes + q.shape[0] <= count
        )
        if ready:
            start = offset // row_bytes
    q_fp8 = attn._q_fp8_pt[start : start + q.shape[0]]
    q_scale = attn._q_scale_pt[start : start + q.shape[0]]
    if not ready:
        ixfops.quant_mla_q_fp8_pt(
            q,
            q_fp8,
            q_scale,
            attn._q_quant_workspace_pt,
            backend="ixformer_native",
        )
    return q_fp8, q_scale


class CQAttentionForward(IluDeepseekV41Attention):
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
        *,
        cache_only: bool = False,
        query_i8: tuple[torch.Tensor, torch.Tensor, torch.dtype] | None = None,
    ) -> torch.Tensor:
        del llama_4_scaling
        (qr, kv), kv_score, indexer_weights = self._normalized_input_projections(
            hidden_states, query_i8
        )
        attn_out = None
        if not cache_only:
            attn_out = self._attn_out[: hidden_states.shape[0]]
            covered = self._covered_tokens(attn_out.shape[0])
            if covered < attn_out.shape[0]:
                attn_out[covered:].zero_()
        self._decode_inv_rope_applied = False
        self._prefill_inv_rope_applied = False
        projection_input = self._prepare_and_attn(
            hidden_states,
            qr,
            kv,
            kv_score,
            indexer_weights,
            positions,
            attn_out,
            cache_only=cache_only,
        )
        if cache_only:
            # No consumer uses this hidden state: the producer ends here and
            # PD discards its sampled token. All transferred caches are ready.
            return hidden_states
        assert attn_out is not None
        if getattr(self, "_grouped_int8_o_proj", False):
            if projection_input is not None:
                from ixformer.inference.functions.models.deepseek_v41.mla_sparse.float.quantized_sparse_mla import (
                    GroupedInt8AttentionOutput,
                )

                if not isinstance(projection_input, GroupedInt8AttentionOutput):
                    raise TypeError("Unsupported grouped attention reader output")
                if not projection_input.inverse_rope_applied:
                    raise ValueError("Grouped WO-A reader did not apply inverse RoPE")
                grouped = self._project_quantized_wo_a(
                    projection_input.values,
                    projection_input.scales,
                    hidden_states.dtype,
                )
            else:
                grouped = self._project_with_rope_wo_a(attn_out, positions)
            return self._project_grouped_wo_b(grouped.flatten(1))
        return self._project_attention_output(attn_out, positions)

    def _project_with_rope_wo_a(self, attn_out, positions):
        return self.wo_a.quant_method.apply_with_rope(
            self.wo_a, attn_out, positions, self.cos_sin
        )

    def _project_quantized_wo_a(self, values, scales, dtype):
        return self.wo_a.quant_method.apply_quantized(
            self.wo_a, values, scales, output_dtype=dtype
        )

    def _project_grouped_wo_b(self, values):
        return self.wo_b(values)

    def _normalized_input_projections(self, hidden_states, query_i8=None):
        raw, kv_score, indexer_weights = self._run_parallel_input_projections(
            hidden_states, query_i8
        )
        return self._split_qkv_and_norm(raw), kv_score, indexer_weights

    def _run_parallel_input_projections(
        self, hidden_states: torch.Tensor, query_i8=None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """The layer's input GEMMs over the same hidden state.

        The v4.1 indexer derives K from the kv-source compressor's latent, so
        unlike v4.0 there is no indexer K GEMM over hidden_states here.

        Official fans these out over aux streams, putting the heaviest
        (``fused_wqa_wkv``) on the default one. They run in sequence here: this
        platform has no aux-stream path wired, and the prefill trace already
        sits at 88-91% GPU occupancy, so there is little to overlap into.
        """
        kv_score, indexer_weights = self._aux_input_projections(hidden_states)
        qr_kv, _ = self.fused_wqa_wkv(hidden_states if query_i8 is None else query_i8)
        return qr_kv, kv_score, indexer_weights

    def _aux_input_projections(self, hidden_states):
        kv_score = None
        indexer_weights = None

        if self.compressor is not None:
            # Local ref so the closure keeps a non-None type.
            compressor = self.compressor
            kv_score = ixfshared.gemm_bf16_bf16_fp32(
                hidden_states,
                compressor.fused_wkv_wgate.weight,
                format="TN",
            )

        if self.indexer is not None:
            # ReplicatedLinear returns (output, bias); bias is None.
            indexer_weights, _ = self.indexer.weights_proj(hidden_states)

        return kv_score, indexer_weights

    def _fused_qnorm_rope_kv_insert(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: (
            dict[str, AttentionMetadata] | list[dict[str, AttentionMetadata]] | None
        ),
    ) -> torch.Tensor:
        """RoPE q in place and publish kv as this layer's window record."""
        self._prefill_q_source = None
        if not isinstance(attn_metadata, dict):
            return q

        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None
        if self.kv_cache_dtype == "fp8_e4m3":
            n = q.shape[0]
            fuse_q = (
                envs.VLLM_ILU_V41_FUSED_Q_QUANT
                and hasattr(self, "_q_fp8_pt")
                and hasattr(self, "_q_scale_pt")
            )
            insert = getattr(self, "_cq_qkv_insert", ixfops.qkv_rope_fp8_pt_insert)
            insert(
                q,
                self.swa_cache_layer.kv_cache,
                kv,
                self._padded_insert_slots(swa_metadata.slot_mapping, n),
                positions,
                self.cos_sin,
                kv_scale=self.kv_scale,
                q_fp8=self._q_fp8_pt[:n] if fuse_q else None,
                q_scale=self._q_scale_pt[:n] if fuse_q else None,
                backend="ixformer_native",
            )
            if fuse_q:
                self._prefill_q_source = (
                    q.data_ptr(),
                    n,
                    q.stride(0) * q.element_size(),
                )
                logger.info_once(
                    "V4.1 fused insert Q-quant: qkv_insert_qquant tokens=%s",
                    n,
                )
            return q
        insert = (
            ixfops.qkv_rope_packed_fp8_insert
            if self.kv_cache_dtype == "fp8_ds_mla"
            else ixfops.qkv_rope_insert
        )
        insert(
            q,
            self.swa_cache_layer.kv_cache,
            kv,
            self._padded_insert_slots(swa_metadata.slot_mapping, q.shape[0]),
            positions,
            self.cos_sin,
        )
        return q

    def _prepare_and_attn(
        self,
        hidden_states: torch.Tensor,
        qr: QueryActivation,
        kv: torch.Tensor,
        kv_score: torch.Tensor | None,
        indexer_weights: torch.Tensor | None,
        positions: torch.Tensor,
        out: torch.Tensor | None,
        *,
        cache_only: bool = False,
    ) -> GroupedInt8AttentionOutput | None:
        """Attention input preparation followed by the sparse indexer and MLA.

        Q preparation and the KV insert precede compression; once the latent is
        ready the main-cache insert and the indexer K insert both run off it,
        and both finish before sparse attention reads either cache.
        """
        attn_metadata = get_forward_context().attn_metadata
        indexer = self.indexer
        compressor = self.compressor

        index_q: torch.Tensor | None = None
        index_weights_out: torch.Tensor | None = None
        latent: torch.Tensor | None = None

        if compressor is not None:
            latent = compressor(
                kv_score,
                positions,
                rotary_emb=self.rotary_emb,
                row_out=self.main_kv_rows if self.is_kv_sender else None,
                scale_out=self.main_kv_scale_rows if self.is_kv_sender else None,
            )
            compressor.insert_cache(
                latent,
                positions,
                self.rotary_emb,
                row_out=self.main_kv_rows if self.is_kv_sender else None,
            )

        project = getattr(self, "_cq_project_q_and_insert", None)
        q = (
            project(qr, kv, positions, attn_metadata)
            if project is not None and not cache_only
            else None
        )
        if q is None:
            q = self._wq_b_proj(qr)
            self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)

        index_q, index_weights_out = None, None

        if indexer is not None:
            index_q, _, index_weights_out = indexer(
                qr,
                latent,
                indexer_weights,
                positions,
                self.indexer_rotary_emb,
            )

        # Caches for this layer are written. The producer counts one call per
        # layer; the rank send starts only after that count hits zero.
        if isinstance(attn_metadata, dict) and has_kv_transfer_group():
            get_kv_transfer_group().save_kv_layer(
                self.prefix, self.kv_cache, attn_metadata
            )

        if cache_only:
            return None
        assert out is not None
        return self._sparse_indexer_and_attn(
            hidden_states,
            index_q,
            index_weights_out,
            q,
            kv,
            positions,
            out,
        )

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> GroupedInt8AttentionOutput | None:
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            output.zero_()
            return None

        assert isinstance(attn_metadata, dict)
        flashmla_metadata = cast(
            IluDeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        swa_metadata = cast(
            "DeepseekSparseSWAMetadata | None",
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None
        swa_only = self.compress_ratio == 0
        self_kv_cache = None if swa_only else self._compressed_kv_cache()

        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens
        quantize_output = (
            getattr(self, "_grouped_int8_o_proj", False)
            and (
                getattr(self, "_fmha_woa", False)
                or (
                    getattr(self, "_woa_input_mode", "legacy") == "reader_int8"
                    and not swa_only
                )
            )
            and num_prefills == 0
            and num_decodes > 0
            and q.shape[0] == num_decode_tokens
        )
        selection = None
        if (
            self.compressed_kv_format is not None
            and not swa_only
            and self.compressed_kv_workspace is not None
            and (
                num_prefills > 0
                or (
                    num_decodes > 0
                    and (
                        self.compressed_kv_workspace.capturing
                        or getattr(self, "compressed_decode_restore", False)
                    )
                )
            )
        ):
            if flashmla_metadata is None or self_kv_cache is None:
                raise RuntimeError(
                    "Compressed KV attention requires FlashMLA metadata and a main cache"
                )
            projection_input = None
            with self.compressed_kv_workspace.read_scope() as workspace:
                selection = self._prepare_compressed_family(
                    q if num_prefills else q[:num_decode_tokens],
                    positions if num_prefills else positions[:num_decode_tokens],
                    output if num_prefills else output[:num_decode_tokens],
                    self_kv_cache,
                    flashmla_metadata,
                    swa_metadata,
                    workspace,
                )
                if num_prefills > 0:
                    prefill_q = q[num_decode_tokens:]
                    prefill_out = output[num_decode_tokens:]
                    self._forward_prefill_as_decode(
                        q=prefill_q,
                        positions=positions[num_decode_tokens:],
                        compressed_k_cache=self_kv_cache,
                        output=prefill_out,
                        attn_metadata=flashmla_metadata if not swa_only else None,
                        swa_metadata=swa_metadata,
                        selection=selection,
                    )
                if num_decodes > 0:
                    decode_out = output[:num_decode_tokens]
                    projection_input = self._forward_decode(
                        q=q[:num_decode_tokens],
                        kv_cache=self_kv_cache,
                        positions=positions[:num_decode_tokens],
                        swa_metadata=swa_metadata,
                        attn_metadata=flashmla_metadata if not swa_only else None,
                        swa_only=swa_only,
                        output=decode_out,
                        selection=selection,
                        quantize_output=quantize_output,
                    )
            return projection_input

        if num_prefills > 0:
            prefill_q = q[num_decode_tokens:]
            prefill_out = output[num_decode_tokens:]

            # Three prefill paths, same math, very different shapes. The
            # default gathers the compressed pool and the window into one bf16
            # workspace and runs a single sparse-MLA kernel over a combined
            # index list. ``_opt`` skips the workspace and merges two paged
            # attentions by LSE. ``_as_decode`` reuses the per-token decode
            # kernel, which treats every query token as its own batch element
            # -- fine for correctness, but the query side is large in prefill.
            self._forward_prefill_as_decode(
                q=prefill_q,
                positions=positions[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                output=prefill_out,
                attn_metadata=flashmla_metadata if not swa_only else None,
                swa_metadata=swa_metadata,
                selection=selection,
            )
        if num_decodes > 0:
            decode_out = output[:num_decode_tokens]
            return self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                positions=positions[:num_decode_tokens],
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata if not swa_only else None,
                swa_only=swa_only,
                output=decode_out,
                selection=selection,
                quantize_output=quantize_output,
            )
        return None

    def _sparse_indexer_and_attn(
        self,
        hidden_states: torch.Tensor,
        index_q: torch.Tensor | None,
        index_weights: torch.Tensor | None,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor,
    ) -> GroupedInt8AttentionOutput | None:
        if self.indexer is not None and index_q is not None:
            assert index_weights is not None
            run_cq_indexer(
                self.indexer.indexer_op,
                hidden_states,
                index_q,
                None,
                index_weights,
            )
            if _DBG_TOPK and self.topk_indices_buffer is not None:
                _dbg_topk(self.prefix, index_q, index_weights, self.topk_indices_buffer)
            if self.compressed_kv_workspace is not None:
                self.compressed_kv_workspace.restore.invalidate()

        return self.forward_mqa(q, kv, positions, out)

    def _cq_decode_mla(
        self,
        q: torch.Tensor,
        swa_indices: torch.Tensor,
        swa_lens: torch.Tensor,
        extra_cache: torch.Tensor | None,
        extra_indices: torch.Tensor | None,
        extra_lens: torch.Tensor | None,
        output: torch.Tensor,
        use_fmhadsa: bool = False,
        *,
        positions: torch.Tensor | None = None,
        prefill: bool = False,
        restore_plan=None,
        quantize_output: bool = False,
        cos_sin_cache: torch.Tensor | None = None,
    ) -> GroupedInt8AttentionOutput | None:
        if quantize_output and self._fmha_woa and self.kv_cache_dtype == "fp8_e4m3":
            grouped = self._grouped_fp8_decode(
                q,
                swa_indices,
                swa_lens,
                extra_cache,
                extra_indices,
                extra_lens,
                positions,
            )
            if grouped is not None:
                return grouped
            if (
                extra_cache is None
                and extra_indices is None
                and extra_lens is None
                and self._swa_bf16_decode(q, swa_indices, swa_lens, positions, output)
            ):
                return None
        return self._sparse_mla(
            q,
            swa_indices,
            swa_lens,
            extra_cache,
            extra_indices,
            extra_lens,
            output,
            use_fmhadsa=use_fmhadsa,
            positions=positions,
            prefill=prefill,
            restore_plan=restore_plan,
            quantize_output=quantize_output,
            cos_sin_cache=cos_sin_cache,
        )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        positions: torch.Tensor,
        swa_metadata: DeepseekSparseSWAMetadata,
        attn_metadata: IluDeepseekV4FlashMLAMetadata | None,
        swa_only: bool = False,
        output: torch.Tensor | None = None,
        selection: CompressedFamilySelection | None = None,
        quantize_output: bool = False,
    ) -> GroupedInt8AttentionOutput | None:
        if output is None and isinstance(swa_metadata, torch.Tensor):
            output = swa_metadata
            swa_metadata = attn_metadata
            attn_metadata = None
            swa_only = self.compress_ratio == 0
        if selection is not None:
            if selection.compact_plan is not None:
                raise ValueError("Compact plans require a pure-prefill family")
            indices, lengths, plan = selection.for_queries(
                slice(0, swa_metadata.num_decode_tokens)
            )
            if (
                getattr(self, "compressed_decode_restore", False)
                and swa_metadata.num_prefills == 0
            ):
                assert swa_metadata.is_valid_token is not None
                lengths = torch.where(
                    swa_metadata.is_valid_token[: swa_metadata.num_decode_tokens],
                    lengths,
                    0,
                )
            if (
                plan is not None
                and selection.plan.restore_start >= swa_metadata.num_decode_tokens
            ):
                plan = plan.scratch
            return self._sparse_mla(
                q,
                swa_metadata.decode_swa_indices,
                swa_metadata.decode_swa_lens,
                kv_cache,
                indices,
                lengths,
                output,
                positions=positions,
                restore_plan=plan,
                quantize_output=quantize_output,
                **{
                    k: v
                    for k, v in self._mla_inv_rope_kwargs(positions).items()
                    if k != "positions"
                },
            )
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens
        extra_cache = None
        extra_indices = None
        extra_lens = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            assert self.topk_indices_buffer is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            token_to_req = swa_metadata.token_to_req_indices
            assert token_to_req is not None
            extra_indices, extra_lens = self._global_indices(
                self.topk_indices_buffer[:num_decode_tokens],
                token_to_req[:num_decode_tokens],
                attn_metadata.block_table[:num_decodes],
                block_size,
                is_valid,
                positions,
            )
            extra_cache = kv_cache
        if (
            not getattr(swa_metadata, "causal", True)
            and getattr(swa_metadata, "decode_swa_indices", None) is not None
            and swa_metadata.decode_swa_indices.shape[-1] >= 256
        ):
            swa_indices = swa_metadata.decode_swa_indices
            swa_lens = swa_metadata.decode_swa_lens
        elif not getattr(swa_metadata, "causal", True):
            swa_indices, swa_lens = self._window_indices(
                swa_metadata, 0, num_decode_tokens, positions
            )
        else:
            swa_indices = swa_metadata.decode_swa_indices
            swa_lens = swa_metadata.decode_swa_lens
        assert swa_indices is not None
        assert swa_lens is not None
        kwargs = dict(positions=positions, quantize_output=quantize_output)
        kwargs.update(self._mla_inv_rope_kwargs(positions))
        return self._cq_decode_mla(
            q,
            swa_indices,
            swa_lens,
            extra_cache,
            extra_indices,
            extra_lens,
            output,
            **kwargs,
        )
