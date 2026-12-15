# SPDX-License-Identifier: Apache-2.0
import importlib.util
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

# Loading the pure admission functions directly also runs these cases on CPU
# hosts where importing vllm_iluvatar.ilu_patch would initialize the GPU stack.
SOURCE = Path(__file__).resolve().parents[3] / (
    "vllm_iluvatar/models/glm5next/eagle_proof_lru.py"
)
module_spec = importlib.util.spec_from_file_location("eagle_proof_lru", SOURCE)
plugin = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(plugin)
eligible = plugin.eligible
install_on_scheduler = plugin.install_on_scheduler

ROLES = [
    ("IluMooncakeStoreConnector", {}, "kv_both"),
    ("IluNixlPushConnector", {}, "kv_producer"),
]
Group = namedtuple("Group", "manager_cls use_eagle spec")


def config():
    return NS(
        model_config=NS(hf_text_config=NS(model_type="glm5_next_text")),
        use_v2_model_runner=True,
        speculative_config=NS(
            method="mtp",
            use_multi_module_mtp=lambda: False,
            use_eagle_block_drop=lambda: True,
        ),
        parallel_config=NS(
            decode_context_parallel_size=1, prefill_context_parallel_size=1
        ),
    )


@pytest.mark.parametrize(
    "variant",
    [
        "active",
        "non-glm",
        "no-mtp",
        "multi",
        "v1",
        "dcp",
        "pcp",
        "pull",
        "decode",
        "no-store",
        "extra",
        "no-drop",
    ],
)
def test_eligible_scope(variant):
    cfg = config()
    roles = list(ROLES)
    if variant == "non-glm":
        cfg.model_config.hf_text_config.model_type = "glm_moe_dsa"
    elif variant == "no-mtp":
        cfg.speculative_config = None
    elif variant == "multi":
        cfg.speculative_config.use_multi_module_mtp = lambda: True
    elif variant == "no-drop":
        cfg.speculative_config.use_eagle_block_drop = lambda: False
    elif variant == "v1":
        cfg.use_v2_model_runner = False
    elif variant == "dcp":
        cfg.parallel_config.decode_context_parallel_size = 2
    elif variant == "pcp":
        cfg.parallel_config.prefill_context_parallel_size = 2
    elif variant == "pull":
        roles[1] = ("IluNixlConnector", {}, "kv_producer")
    elif variant == "decode":
        roles[1] = ("IluNixlPushConnector", {}, "kv_consumer")
    elif variant == "no-store":
        roles.pop(0)
    elif variant == "extra":
        roles.append(("OffloadingConnector", {}, None))
    assert eligible(cfg, roles) is (variant == "active")


@pytest.mark.parametrize(
    "case",
    [
        "drop",
        "low",
        "reconciled-shorter",
        "referenced",
        "null",
        "evicted",
        "mru",
        "without-drop",
        "no-fine",
        "divergent",
        "other-manager",
        "zero",
        "pp-error",
        "outside-admission",
        "repeated-lookup",
        "other-width",
    ],
)
def test_only_the_accepted_separate_proof_can_move(case):
    keylist = [bytes([n]) for n in range(6)]
    free_tail = object()
    block = NS(
        block_id=10,
        ref_cnt=int(case == "referenced"),
        is_null=case == "null",
        next_free_block=free_tail if case == "mru" else object(),
    )
    events = []
    queue = NS(
        fake_free_list_tail=free_tail,
        remove=lambda b: events.append(("remove", b)),
        append=lambda b: events.append(("append", b)),
    )

    def get(key, groups):
        assert key == keylist[2] and tuple(groups) == (0,)
        return None if case == "evicted" else [block]

    pool = NS(free_block_queue=queue, get_cached_block=get)
    hit = 2 if case == "low" else (0 if case == "zero" else 4)

    class Full:
        @classmethod
        def find_longest_cache_hit(cls, **kwargs):
            return (), hit

    spec = NS(block_size=6 if case == "other-width" else 4)
    group = Group(Full, case != "without-drop", spec)
    coord = NS(
        enable_partial_hash_hits=case != "no-fine",
        hash_block_size=2,
        attention_groups=[group],
    )
    request = NS(request_id="test")
    returned = (object(), 2 if case == "reconciled-shorter" else hit, 0, False)
    calls = []

    def do_find():
        return coord.attention_groups[0].manager_cls.find_longest_cache_hit(
            block_hashes=keylist,
            kv_cache_group_ids=[0],
            kv_cache_spec=spec,
            block_pool=pool,
            drop_eagle_block=True,
            alignment_tokens=2,
            dcp_world_size=1,
            pcp_world_size=1,
            max_length=8,
        )

    def original(req):
        calls.append(req)
        do_find()
        if case == "pp-error":
            raise ValueError("native lookup failed")
        if case == "repeated-lookup":
            do_find()
        return returned

    scheduler = NS(
        kv_cache_manager=NS(coordinator=coord),
        connector=NS(supports_divergent_local_hybrid_hits=case == "divergent"),
        _get_local_prefix_cache_hit=original,
    )
    active = install_on_scheduler(
        scheduler, object if case == "other-manager" else Full
    )
    assert active == (
        case
        not in ("without-drop", "no-fine", "divergent", "other-manager", "other-width")
    )
    if case == "pp-error":
        with pytest.raises(ValueError, match="native lookup failed"):
            scheduler._get_local_prefix_cache_hit(request)
        do_find()
    elif case == "outside-admission":
        do_find()
    else:
        assert scheduler._get_local_prefix_cache_hit(request) is returned
    assert events == (
        [("remove", block), ("append", block)]
        if case in ("drop", "repeated-lookup")
        else []
    )
    assert calls == ([] if case == "outside-admission" else [request])
    assert block.ref_cnt == int(case == "referenced")


def test_missing_model_config():
    assert not eligible(NS(), ROLES)
