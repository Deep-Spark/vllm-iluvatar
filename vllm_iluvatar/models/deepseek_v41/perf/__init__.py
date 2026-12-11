# SPDX-License-Identifier: Apache-2.0
"""Architecture-dispatched DeepSeek-V4.1 performance implementations."""


def register_model() -> None:
    from vllm_iluvatar.ilu_util.arch import is_ivcore11, is_ivcore30

    if is_ivcore30():
        from . import ivcore30

        ivcore30.register_model()
    elif is_ivcore11():
        from . import ivcore11

        ivcore11.register_model()
