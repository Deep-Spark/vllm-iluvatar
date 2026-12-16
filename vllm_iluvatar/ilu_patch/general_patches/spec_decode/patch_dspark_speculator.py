# SPDX-License-Identifier: Apache-2.0
"""Wire DSpark sampling, direct draft context and optional backbone graphs.

Use draft capabilities to select local logits and projected context. Keep
the original methods for unsupported drafts and sampling modes.
"""

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__, _apply, detail="DSpark sampling, context and backbone graphs"
    )


def _apply() -> None:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as impl

    DSparkSpeculator._ilu_try_init_eager_graph = impl.try_init_backbone_graph
    # Keep the community body for top-k / models without local-head APIs.
    DSparkSpeculator._ilu_community_sample_sequential = (
        DSparkSpeculator._sample_sequential
    )
    # [ILU override] _sample_sequential — delta: optional shard-local logits.
    DSparkSpeculator._sample_sequential = impl.sample_sequential
    DSparkSpeculator._ilu_community_load_draft_model = DSparkSpeculator.load_draft_model
    # [ILU override] load_draft_model — delta: bind optional context destination.
    DSparkSpeculator.load_draft_model = impl.load_draft_model
    DSparkSpeculator._ilu_community_propose = DSparkSpeculator.propose
    # [ILU override] propose — delta: reuse the target-projected context buffer.
    DSparkSpeculator.propose = impl.propose
    if hasattr(DSparkSpeculator, "_generate_draft"):
        DSparkSpeculator._generate_draft = impl.make_generate_draft(
            DSparkSpeculator._generate_draft
        )
