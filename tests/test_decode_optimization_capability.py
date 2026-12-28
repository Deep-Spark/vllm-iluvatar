# SPDX-License-Identifier: Apache-2.0
"""CPU branch regression: execute real selectors with explicit binary stand-ins.

No Torch/vLLM/ixformer imports, device discovery or GPU allocations. These tests
prove selection and error propagation, not native numerical correctness.
"""

import __future__

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    code = compile(
        ast.Module(body=[node], type_ignores=[]),
        path,
        "exec",
        flags=__future__.annotations.compiler_flag,
    )
    exec(code, namespace)
    return namespace[name]


class Tensor:
    is_cuda = True
    dtype = "float32"
    device = "cuda:0"
    ndim = 2
    shape = (2, 256)

    def is_contiguous(self):
        return True

    def numel(self):
        return self.shape[0] * self.shape[1]


class CapabilityTest(unittest.TestCase):
    def run_selector(self, arch, selector, mode="radix", shape=(2, 256)):
        events = []
        opt = ModuleType("vllm.envs")
        arch_module = ModuleType("vllm_iluvatar.ilu_util.arch")
        exec(
            (ROOT / "vllm_iluvatar/ilu_util/arch.py").read_text(), arch_module.__dict__
        )
        opt.VLLM_ILU_GLM_SAMPLING_MODE = mode
        opt.VLLM_ILU_GLM_MOE_PREPARE_FUSION = True
        cuda = ModuleType("ixformer.cuda")
        cuda.cuda_arch = arch
        functions = ModuleType("ixformer.inference.functions")

        def native(*args, **kwargs):
            events.append("native")
            raise RuntimeError("native error must propagate")

        functions.moe_grouped_topk = lambda *a, **k: (
            events.append("original") or "weights",
            "ids",
        )
        functions.moe_sigmoid_topk = native
        functions.sampling_radix_top_p = native
        functions.sampling_sorted_top_p = native
        model = ModuleType("vllm.config.model")
        model.PROCESSED_LOGPROBS_MODES = ("processed_logprobs",)
        logger = ModuleType("vllm.logger")
        logger.init_logger = lambda *a: SimpleNamespace(info_once=lambda *a: None)
        fake_modules = {
            m.__name__: m for m in (opt, arch_module, cuda, functions, model, logger)
        }
        # Block parent package initialization too: importing a dotted alias
        # otherwise initializes the real ixformer even with its leaf mocked.
        for name in (
            "ixformer",
            "ixformer.inference",
            "vllm",
            "vllm.config",
            "vllm_iluvatar",
            "vllm_iluvatar.ilu_util",
        ):
            parent = ModuleType(name)
            parent.__path__ = []
            fake_modules[name] = parent
        for name, module in list(fake_modules.items()):
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(fake_modules[parent], child, module)
        torch = SimpleNamespace(float32="float32", bfloat16="bf16", float16="fp16")
        # A CQ selector is exercised with no explicit RNG noise. Non-CQ must
        # return before reaching either sort or the RNG allocation below.
        torch.empty_like = lambda *a: (_ for _ in ()).throw(
            AssertionError("RNG touched")
        )
        x = Tensor()
        x.shape = shape
        x.sort = lambda **k: (x, x)
        sampler = SimpleNamespace(use_fp64_gumbel=False, logprobs_mode="raw_logprobs")
        p = Tensor()
        p.ndim, p.shape = 1, (shape[0],)
        with patch.dict(sys.modules, fake_modules):
            self.assertEqual(arch_module.is_ivcore30(), arch == "ivcore30")
            if selector == "sampler":
                original = lambda *a: (events.append("original") or "tokens", None)
                fn = load_function(
                    "vllm_iluvatar/v1/sample/ops/glm_sampling.py",
                    "forward_native",
                    {"torch": torch, "_original_forward_native": original},
                )
                args = (sampler, x, {}, None, p)
            else:
                fn = load_function(
                    "vllm_iluvatar/model_executor/layers/fused_moe/router/ilu_grouped_topk_router.py",
                    "grouped_topk",
                    {"torch": torch, "is_ivcore30": arch_module.is_ivcore30},
                )
                args = (x, x, 8, True, 1, 1, "sigmoid", 1.0, Tensor())
            expected_native = (
                selector == "sampler"
                and mode != "off"
                and arch == "ivcore30"
                and (0 < shape[0] <= 65535 and 0 < x.numel() <= 2147483647)
            )
            if expected_native:
                with self.assertRaisesRegex(RuntimeError, "must propagate"):
                    fn(*args)
                self.assertEqual(events, ["native"])
            else:
                fn(*args)
                self.assertEqual(events, ["original"])
                # Mixed seeded batches must fall back before any RNG noise.
                if selector == "sampler":
                    fn(sampler, x, {0: object()}, None, p)
                    self.assertEqual(events, ["original", "original"])

    def test_binary_architecture_matrix(self):
        for arch in (None, "ivcore11", "ivcore40", "unknown", "ivcore30"):
            for selector in ("sampler", "router"):
                for mode in ("off", "sorted", "radix"):
                    with self.subTest(arch=arch, selector=selector, mode=mode):
                        self.run_selector(arch, selector, mode)

    def test_sampling_native_size_limits(self):
        for shape in ((0, 256), (65536, 1), (65535, 32769)):
            with self.subTest(shape=shape):
                self.run_selector("ivcore30", "sampler", shape=shape)


class PreparationSelectionTest(unittest.TestCase):
    """Evaluate real pre-mutation predicates; no numerical fallback claim."""

    def predicate(self, path, selector, namespace):
        tree = ast.parse((ROOT / path).read_text())
        if selector == "standard":
            node = next(
                n.test
                for n in ast.walk(tree)
                if isinstance(n, ast.If) and "MOE_PREPARE" in ast.unparse(n.test)
            )
        else:
            node = next(
                n.value
                for n in ast.walk(tree)
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == selector for t in n.targets)
            )
        return eval(compile(ast.Expression(node), path, "eval"), namespace)

    def test_moe_padded_k_predicates(self):
        for selector, file in (
            ("fuse_quant", "nn_moe.py"),
            ("standard", "nn_experts.py"),
        ):
            path = (
                "vllm_iluvatar/model_executor/layers/quantization/backends/w4a8/" + file
            )
            for hidden, expected in ((192, False), (256, True), (8193, False)):
                x = Tensor()
                x.dtype, x.shape = "bf16", (2, hidden)
                ns = {
                    "envs": SimpleNamespace(VLLM_ILU_GLM_MOE_PREPARE_FUSION=True),
                    "is_ivcore30": lambda: True,
                    "input_scale": None,
                    "x": x,
                    "hidden_states": x,
                    "torch": SimpleNamespace(bfloat16="bf16"),
                    "self": SimpleNamespace(gemm1_info=SimpleNamespace(pad_k=256)),
                }
                with self.subTest(selector=selector, hidden=hidden):
                    self.assertEqual(self.predicate(path, selector, ns), expected)

    def test_dsa_constructor_heads(self):
        path = "vllm_iluvatar/models/glm_moe_dsa/attention.py"
        tree = ast.parse((ROOT / path).read_text())
        node = next(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and t.attr == "_decode_prepare_enabled"
                for t in n.targets
            )
        )
        for heads in (8, 16, 32, 48, 64):
            a = SimpleNamespace(
                use_fp8_attn=True,
                num_heads=heads,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
            )
            ns = {
                "envs": SimpleNamespace(VLLM_ILU_GLM_DSA_PREPARE_FUSION=True),
                "is_ivcore30": lambda: True,
                "self": a,
            }
            with self.subTest(heads=heads):
                self.assertEqual(
                    eval(compile(ast.Expression(node), path, "eval"), ns),
                    heads in (16, 32, 64),
                )

    def test_dsa_forward_fallback_predicates(self):
        path = "vllm_iluvatar/models/glm_moe_dsa/attention.py"
        reasons = (
            "eligible",
            "pcp",
            "unfrozen",
            "block",
            "dtype",
            "zero",
            "too_many",
            "cache",
            "partial",
            "mirror",
            "weight",
            "disabled",
            "unknown_binary",
        )
        for reason in reasons:
            a = SimpleNamespace(
                _decode_prepare_enabled=reason != "disabled",
                _fp8_kv_scale_frozen=reason != "unfrozen",
            )
            q = SimpleNamespace(dtype="float" if reason == "dtype" else "bf16")
            ns = {
                "self": a,
                "use_pcp": reason == "pcp",
                "q": q,
                "is_ivcore30": lambda reason=reason: reason != "unknown_binary",
                "kv_rms_weight": None if reason == "weight" else object(),
                "num_actual_toks": (
                    0 if reason == "zero" else 65536 if reason == "too_many" else 17
                ),
                "attn_metadata": SimpleNamespace(
                    block_size=32 if reason == "block" else 64
                ),
                "write_kv": SimpleNamespace(numel=lambda r=reason: int(r != "cache")),
                "targets": (object(), object()) if reason == "mirror" else None,
                "torch": SimpleNamespace(
                    bfloat16="bf16",
                    cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
                ),
            }
            ns["num_write_rows"] = ns["num_actual_toks"] - int(reason == "partial")
            ns["can_fuse_write"] = self.predicate(path, "can_fuse_write", ns)
            with self.subTest(reason=reason):
                self.assertEqual(
                    self.predicate(path, "use_decode_prepare", ns), reason == "eligible"
                )

    def test_pcp_guard_mutation_is_detected(self):
        """Other conditions pass; removing only PCP exclusion hits the sentinel.

        This is a CPU predicate mutation proof, not a PCP forward test:
        the v0.31 branch does not contain the GLM PCP implementation.
        """
        import copy

        path = "vllm_iluvatar/models/glm_moe_dsa/attention.py"
        tree = ast.parse((ROOT / path).read_text())
        node = next(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "can_fuse_write" for t in n.targets
            )
        )
        ns = {
            "use_pcp": True,
            "num_actual_toks": 1,
            "num_write_rows": 1,
            "write_kv": SimpleNamespace(numel=lambda: 1),
            "targets": None,
        }
        self.assertFalse(eval(compile(ast.Expression(node), path, "eval"), ns))

        class RemovePcpGuard(ast.NodeTransformer):
            def visit_UnaryOp(self, n):
                if (
                    isinstance(n.op, ast.Not)
                    and isinstance(n.operand, ast.Name)
                    and n.operand.id == "use_pcp"
                ):
                    return ast.copy_location(ast.Constant(True), n)
                return self.generic_visit(n)

        mutant = ast.fix_missing_locations(RemovePcpGuard().visit(copy.deepcopy(node)))
        self.assertTrue(eval(compile(ast.Expression(mutant), path, "eval"), ns))
        with self.assertRaisesRegex(AssertionError, "PCP selected local-only"):
            if eval(compile(ast.Expression(mutant), path, "eval"), ns):
                raise AssertionError("PCP selected local-only glm_dsa_prepare")


class PrefillQPackTest(unittest.TestCase):
    path = ROOT / "vllm_iluvatar/models/glm_moe_dsa/attention.py"

    @classmethod
    def setUpClass(cls):
        tree = ast.parse(cls.path.read_text())
        cls.sparse, cls.outer = [
            next(
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == name
            )
            for name in ("IluGlmMoeDsaSparseMLA", "IluGlmMoeDsaMLAAttention")
        ]

    def method(self, owner, name):
        return next(
            node
            for node in owner.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )

    def execute(self, nodes, namespace):
        exec(
            compile(
                ast.Module(body=nodes, type_ignores=[]),
                str(self.path),
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            namespace,
        )

    def test_request_guard(self):
        meta = dict(
            num_prefills=1,
            num_decode_tokens=0,
            pcp_world_size=1,
            block_size=64,
            num_actual_tokens=8,
        )
        ns = {"torch": SimpleNamespace(bfloat16="bf16")}
        self.execute([self.method(self.sparse, "_can_fuse_prefill_q_pack")], ns)
        for case, changes in (
            ("eligible", {}),
            ("off", {}),
            ("unfrozen", {}),
            ("dtype", {}),
            ("empty_cache", {}),
            ("mixed", {"num_decode_tokens": 1}),
            ("decode", {"num_prefills": 0}),
            ("pcp", {"pcp_world_size": 2}),
            ("page", {"block_size": 16}),
            ("empty_tokens", {"num_actual_tokens": 0}),
            ("overflow", {"num_actual_tokens": 9}),
        ):
            with self.subTest(case=case):
                metadata = SimpleNamespace(**(meta | changes))
                model = SimpleNamespace(
                    prefix="layer",
                    _fp8_kv_scale_frozen=case != "unfrozen",
                    _prefill_q_pack_no_kv_slots=None
                    if case == "off"
                    else SimpleNamespace(numel=lambda: 8),
                    kv_cache=SimpleNamespace(
                        numel=lambda key=case: 0 if key == "empty_cache" else 40960
                    ),
                )
                q = SimpleNamespace(dtype="fp32" if case == "dtype" else "bf16")
                self.assertEqual(
                    ns["_can_fuse_prefill_q_pack"](model, q, metadata),
                    case == "eligible",
                )

    def test_forward_preserves_stock_kv(self):
        # Run both model forwards. Views keep identity so we can distinguish
        # normalized KV and real slot IDs from their raw and masked counterparts.
        def view(name):
            tensor = MagicMock(name=name)
            tensor.__getitem__.return_value = tensor
            for op in ("view", "unsqueeze", "squeeze", "flatten"):
                getattr(tensor, op).return_value = tensor
            return tensor

        raw, normed, k_rope, pos, q, q_nope, q_rope, real_slots = map(
            view, ("raw", "normed", "k_rope", "pos", "q", "q_nope", "q_rope", "slots")
        )
        q.shape = (2, 64, 192)
        q.split.return_value = (q_nope, q_rope)
        q_nope.stride.side_effect = {0: 64 * 512, 1: 512}.__getitem__
        q_nope.view.return_value = q_nope
        metadata = SimpleNamespace(
            num_actual_tokens=2,
            pcp_world_size=1,
            slot_mapping=real_slots,
            block_size=64,
        )
        from contextlib import nullcontext

        kernel = Mock()
        ns = {
            "nullcontext": nullcontext,
            "get_forward_context": lambda: SimpleNamespace(attn_metadata=metadata),
            "ixf_ops": kernel,
            "logger": Mock(),
            "_fuse_q_a_norm_quant": Mock(),
        }
        self.execute([self.method(self.sparse, "forward")], ns)
        sparse_forward = ns["forward"]
        self.execute([self.method(self.outer, "forward")], ns)
        outer = Mock()
        outer.indexer = None
        outer.q_b_proj.return_value = (q,)
        projection = Mock()
        projection.split.return_value = (object(), raw, k_rope, None)
        outer.fused_qkv_a_proj.return_value = (projection,)
        outer.kv_a_layernorm.return_value = normed
        outer.o_proj.return_value = (object(),)
        sparse = outer.mla_attn
        sparse._decode_prepare_enabled = sparse.use_rms_rope_fp8_kv_fusion = False
        sparse.kv_cache.numel.return_value = 40960
        sparse.hisparse_read_enabled.return_value = False
        sparse.begin_hisparse_kv_write.return_value = SimpleNamespace(
            cache=None,
            attn_kv=sparse.kv_cache,
            write_kv=sparse.kv_cache,
            write_slots=real_slots,
            num_write_rows=2,
        )
        sparse._kv_write_targets.return_value = [(sparse.kv_cache, real_slots)]
        sparse._prefill_q_pack_no_kv_slots = [-1, -1, -1]
        (
            sparse.num_heads,
            sparse.qk_rope_head_dim,
            sparse.kv_lora_rank,
            sparse.v_head_dim,
        ) = 64, 64, 512, 128
        sparse._k_up_proj.return_value = q_nope
        sparse.use_fp8_attn = True
        sparse.rotary_emb.side_effect = lambda positions, qr, kr: (qr, kr)
        sparse.side_effect = lambda *args, **kwargs: sparse_forward(
            sparse, *args, **kwargs
        )
        ns["is_ivcore30"] = lambda: True
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                outer.reset_mock()
                kernel.reset_mock()
                sparse._can_fuse_prefill_q_pack.return_value = enabled
                ns["forward"](outer, pos, object())
                outer.kv_a_layernorm.assert_called_once_with(raw)
                kernel.rms_norm.assert_not_called()
                kernel.fused_glm_dsa_rmsnorm_rope_fp8_kv_insert.assert_not_called()
                kernel.glm_dsa_fp8_kv_insert.assert_called_once_with(
                    normed,
                    k_rope,
                    sparse.kv_cache,
                    real_slots,
                    sparse._k_scale,
                    metadata.block_size,
                )
                if enabled:
                    sparse.rotary_emb.assert_not_called()
                    kernel.glm_dsa_prepare.assert_called_once_with(
                        q_nope,
                        q_rope,
                        k_rope,
                        normed,
                        outer.kv_a_layernorm.weight,
                        sparse.kv_cache,
                        [-1, -1],
                        pos,
                        sparse.rotary_emb._match_cos_sin_cache_dtype.return_value,
                        sparse._k_scale,
                    )
                    prepared = kernel.glm_dsa_prepare.return_value
                else:
                    sparse.rotary_emb.assert_called_once_with(pos, q_rope, k_rope)
                    kernel.glm_dsa_prepare.assert_not_called()
                    prepared = None
                sparse._sparse_attend.assert_called_once_with(
                    q_nope,
                    q_rope,
                    sparse.kv_cache,
                    metadata,
                    prepared,
                    hisparse=False,
                    prepared_q_bf16=None,
                )
                sparse.end_hisparse_kv_write.assert_called_once_with(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
