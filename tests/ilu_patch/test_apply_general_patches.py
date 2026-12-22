# SPDX-License-Identifier: Apache-2.0
"""``apply_general_patches`` isolates a single module failure."""

from types import SimpleNamespace

import vllm_iluvatar.ilu_patch as ilu_patch


class _Info:
    def __init__(self, name, ispkg=False):
        self.name = name
        self.ispkg = ispkg


def test_failed_patch_does_not_stop_later_modules(monkeypatch):
    applied = []

    real_import = ilu_patch.importlib.import_module

    def fake_import(name, package=None):
        if name == ilu_patch._PATCH_PACKAGES[0]:
            return SimpleNamespace(__path__=["unused"], __name__=name)
        if name.endswith(".bad"):
            raise ImportError("boom")
        if name.startswith(ilu_patch._PATCH_PACKAGES[0] + "."):
            return SimpleNamespace(register=lambda n=name: applied.append(n))
        return real_import(name, package)

    monkeypatch.setattr(ilu_patch, "_applied", False)
    monkeypatch.setattr(ilu_patch.importlib, "import_module", fake_import)
    monkeypatch.setattr(
        ilu_patch.pkgutil,
        "walk_packages",
        lambda *a, **k: [
            _Info("vllm_iluvatar.ilu_patch.general_patches.good"),
            _Info("vllm_iluvatar.ilu_patch.general_patches.bad"),
            _Info("vllm_iluvatar.ilu_patch.general_patches.also_good"),
        ],
    )

    ilu_patch.apply_general_patches()

    assert applied == [
        "vllm_iluvatar.ilu_patch.general_patches.good",
        "vllm_iluvatar.ilu_patch.general_patches.also_good",
    ]
