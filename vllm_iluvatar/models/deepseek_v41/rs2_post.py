import torch


class Fp32StripReduction:
    """Pipeline three strip slots, retain FP32 until the model's BF16 output store."""

    def __init__(self, comm):
        self.comm = comm
        self.pending = None
        self.finishes = []

    def input(self, index, target):
        """Acquire the ring slot before gather writes into it on the compute stream."""
        assert self.comm.rs2_hybrid
        self.comm.wait_rs2_slot_free(index)
        return self.comm.rs2_input_view(index, tuple(target.shape), torch.bfloat16)

    def launch(self, index, source, target, staged=False):
        if self.pending is not None:
            self._mid()
        if staged:
            v = source
        else:
            self.comm.wait_rs2_slot_free(index)
            v = self.comm.rs2_input_view(
                index,
                tuple(target.shape),
                torch.bfloat16 if self.comm.rs2_hybrid else torch.float32,
            )
            v.copy_(source)
        self.pending = (
            self.comm.launch_rs2_stage1(v, slot_idx=index, input_is_staged=True),
            target,
        )

    def _mid(self):
        h, target = self.pending
        self.finishes.append((self.comm.run_rs2_mid_and_launch_stage2(h), target))
        self.pending = None

    def seal(self):
        if self.pending is not None:
            self._mid()

    def finish(self):
        self.seal()
        for h, target in self.finishes:
            out = torch.empty_like(target, dtype=torch.float32)
            self.comm.finish_rs2_stage2(h, out)
            target.copy_(out)
