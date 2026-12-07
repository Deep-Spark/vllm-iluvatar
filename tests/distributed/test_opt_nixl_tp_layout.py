# SPDX-License-Identifier: Apache-2.0
"""Pure byte-layout contracts for independent P/D memory registrations."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "nixl_tp_layout_contract",
    ROOT
    / "vllm_iluvatar/distributed/kv_transfer/kv_connector/v1/opt_nixl/tp_layout.py",
)
layout = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = layout
spec.loader.exec_module(layout)


class TpLayoutContracts(unittest.TestCase):
    def adjust(
        self,
        local_tp,
        remote_tp,
        local_rank=0,
        remote_rank=0,
        heads=4,
        replicated=False,
        mamba=False,
        local=((0, 24576),),
        remote=((0, 6144),),
        strides=(24576, 24576),
        dp=0,
    ):
        return layout.TpLayoutAdjuster(
            local_rank, local_tp, remote_rank, remote_tp, dp, heads, replicated, mamba
        ).adjust(
            local_ptr_ids=[3],
            remote_ptr_ids=[9],
            local_desc=[list(local)],
            remote_desc=[list(remote)],
            local_block_len=[strides[0]],
            remote_block_len=[strides[1]],
        )

    def test_scatter_uses_independent_large_offsets_and_padded_strides(self):
        left = ((1 << 34) // 24576 + 7) * 24576
        right = ((1 << 33) // 32768 + 2) * 32768 + 1024
        for rank in range(4):
            result = self.adjust(
                1,
                4,
                remote_rank=rank,
                local=((left, 24576),),
                remote=((right, 6144),),
                strides=(24576, 32768),
            )
            self.assertEqual(result.local.desc, [[(left + rank * 6144, 6144)]])
            self.assertEqual(result.remote.desc, [[(right, 6144)]])
            self.assertEqual(result.remote.block_len, [32768])

    def test_gather_writes_each_head_once(self):
        for rank in range(4):
            result = self.adjust(
                4,
                1,
                local_rank=rank,
                local=((32768, 6144),),
                remote=((3 * 24576, 24576),),
                strides=(32768, 24576),
            )
            self.assertEqual(result.pointer_write, [True])
            self.assertEqual(result.remote.desc, [[(3 * 24576 + rank * 6144, 6144)]])

    def test_scatter_accepts_independent_non_aligned_layer_origins(self):
        for rank in range(4):
            result = self.adjust(
                1,
                4,
                remote_rank=rank,
                local=((30095179776, 76032),),
                remote=((123456, 19008),),
                strides=(76032, 19008),
            )
            self.assertEqual(result.local.desc, [[(30095179776 + rank * 19008, 19008)]])
            self.assertEqual(result.remote.desc, [[(123456, 19008)]])

    def test_replicated_state_has_one_writer_per_destination(self):
        for dp in range(4):
            writers = [
                self.adjust(
                    4,
                    1,
                    local_rank=r,
                    replicated=True,
                    local=((24576, 1024),),
                    remote=((8192, 1024),),
                    strides=(24576, 32768),
                    dp=dp,
                ).pointer_write[0]
                for r in range(4)
            ]
            self.assertEqual(sum(writers), 1)

    def test_head_replication_reduces_scatter_ratio(self):
        for rank in range(4):
            result = self.adjust(
                1,
                4,
                remote_rank=rank,
                heads=2,
                local=((256, 128),),
                remote=((1024, 64),),
                strides=(512, 2048),
            )
            self.assertEqual(result.local.desc, [[(256 + (rank // 2) * 64, 64)]])

    def test_mamba_segments_use_their_own_offsets(self):
        result = self.adjust(
            1,
            4,
            remote_rank=2,
            mamba=True,
            local=((1024, 64), (1280, 128)),
            remote=((64, 16), (96, 32)),
            strides=(2048, 512),
        )
        self.assertEqual(result.local.desc, [[(1056, 16), (1344, 32)]])
        self.assertEqual(result.remote.desc, [[(64, 16), (96, 32)]])

    def test_payload_and_page_violations_fail_before_transfer(self):
        for kwargs in (
            {"local": ((0, 24575),)},
            {"remote": ((24000, 24577),)},
            {"local": ((-1, 24576),)},
            {"strides": (0, 24576)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.adjust(1, 4, **kwargs)


if __name__ == "__main__":
    unittest.main()
