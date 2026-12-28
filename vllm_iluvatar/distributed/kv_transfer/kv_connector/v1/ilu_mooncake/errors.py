# SPDX-License-Identifier: Apache-2.0
"""Fatal errors that require the worker process to stop."""


class MooncakeWorkerFatalError(RuntimeError):
    """KV pages or the TP communication group cannot be used safely."""
