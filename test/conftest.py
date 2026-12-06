import gc

import jax
import pytest


@pytest.fixture(scope="module", autouse=True)
def clear_jax_compilation_cache():
    """Keep compiled executables from accumulating across test modules."""
    yield
    # Retain JIT reuse within each module, then release executable mappings so
    # a full test run stays below the process's vm.max_map_count limit.
    jax.clear_caches()
    gc.collect()
