# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the PP speculative draft alignment."""

from __future__ import annotations

from types import SimpleNamespace

from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
    patch_pp_spec_schedule as draft,
)


def test_draft_registration_is_independent(monkeypatch):
    from vllm.v1.core.sched import scheduler as community

    from vllm_iluvatar.ilu_patch import general_patch

    class Scheduler:
        def update_draft_token_ids(self, drafts):
            self.requests["r"].spec_token_ids = drafts.draft_token_ids[0]

    monkeypatch.setattr(community, "Scheduler", Scheduler)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    draft.register()
    installed = Scheduler.update_draft_token_ids
    draft.register()
    draft._apply()
    assert Scheduler.update_draft_token_ids is installed
    scheduler = Scheduler()
    request = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=1,
        num_computed_tokens=11,
        num_in_flight_tokens=0,
        spec_token_ids=[],
        is_finished=lambda: False,
    )
    scheduler.requests = {"r": request}
    scheduler.update_draft_token_ids(
        SimpleNamespace(req_ids=["r"], draft_token_ids=[[1, 2]])
    )
    assert request.num_computed_tokens == 10
    assert request.spec_token_ids == [1, 2]


def test_equal_computed_with_inflight_drops_drafts():
    """In-flight sample already covers this position; do not rewind."""
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=10,
        num_in_flight_tokens=6,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    draft._align_computed_for_drafts(scheduler, drafts)
    assert req.num_computed_tokens == 10
    assert req.spec_token_ids == []


def test_equal_computed_rolls_back_one_for_bonus_row():
    """Idle computed == tokens: restore tokens-1 so schedule yields drafts+bonus."""
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=10,
        num_in_flight_tokens=0,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    draft._align_computed_for_drafts(scheduler, drafts)
    assert req.num_computed_tokens == 9
    assert req.spec_token_ids == [1, 2, 3, 4, 5]


def test_drop_drafts_when_pp_ahead():
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=15,
        num_in_flight_tokens=0,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    draft._align_computed_for_drafts(scheduler, drafts)
    assert req.spec_token_ids == []
    assert req.num_computed_tokens == 15


def test_behind_computed_unchanged():
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=9,
        num_in_flight_tokens=0,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    draft._align_computed_for_drafts(scheduler, drafts)
    assert req.num_computed_tokens == 9
    assert req.spec_token_ids == [1, 2, 3, 4, 5]
