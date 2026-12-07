# SPDX-License-Identifier: Apache-2.0
"""Dependency-free bounded replay contracts; also runnable with unittest."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


policy = load_module(
    "step5_pd_policy_contract", "vllm_iluvatar/models/step5/ilu_pd/policy.py"
)


class ReplayContracts(unittest.TestCase):
    def test_all_prompt_residues_fit_retained_history(self):
        for tokens in range(1, 280_001):
            plan = policy.replay_plan(tokens, 0)
            self.assertEqual(plan.resume % policy.ALIGNMENT, 0)
            self.assertLess(plan.resume, tokens)
            if plan.resume:
                self.assertLessEqual(tokens - plan.resume, policy.EXTRA_RETAINED)
                boundary = (tokens - 2 - 16) // 768 * 768
                self.assertLessEqual(
                    (plan.invalid_before + 15) // 16 * 16, boundary - 512
                )

    def test_recent_partial_hit_resumes_its_certified_boundary(self):
        for tail in (1, 768, 769, 3120):
            plan = policy.replay_plan(7680 + tail, 7680)
            self.assertEqual((plan.resume, plan.invalid_before), (7680, 0))

    def test_old_partial_hit_replays_recent_retained_rows(self):
        for tokens in (64_000, 256_000, 270_400):
            self.assertEqual(
                policy.replay_plan(tokens, 768), policy.replay_plan(tokens, 0)
            )

    def test_local_tail_requires_a_strict_aligned_hit(self):
        for tail in (1, 767, 768):
            self.assertTrue(policy.can_complete_local_tail(7680 + tail, 7680))
        for prompt, hit in (
            (7680, 0),
            (7680, 7680),
            (7681, 7681),
            (7682, 7681),
            (8449, 7680),
        ):
            self.assertFalse(policy.can_complete_local_tail(prompt, hit))

    def test_invalid_hit_is_rejected(self):
        for prompt, hit in ((0, 0), (10, -1), (10, 10), (1000, 16)):
            with self.assertRaises(ValueError):
                policy.replay_plan(prompt, hit)


if __name__ == "__main__":
    unittest.main()
