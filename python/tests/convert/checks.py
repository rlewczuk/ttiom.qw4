# SPDX-License-Identifier: Apache-2.0
"""Test helpers for converter tests: gguf_reader closes its file when its block ends, and raised keeps no
traceback."""

import contextlib
import sys
import types

import gguf
import pytest


def _lone_local_refs() -> int:
    obj = object()
    return sys.getrefcount(obj)


# What sys.getrefcount reports for an object only a local holds: 2 on CPython 3.12 (the local and the argument), but
# the interpreter may count differently (3.14 documents smaller values), so it is measured, not assumed.
_LONE_LOCAL_REFS = _lone_local_refs()


@contextlib.contextmanager
def gguf_reader(path, mode="r"):
    """A gguf.GGUFReader of path whose mapping, and so its fd, is closed when the block ends. gguf-py's reader has
    no close(): its np.memmap stays mapped until the last view is freed, which a reference cycle defers to a garbage
    collection (FLAKY-CHECKPOINT-FD-COUNT). Copy out (int(), .copy(), .contents(), .tolist()) what the test uses
    after the block: a view of the file still alive at its end fails here, since closing would unmap it under the
    view. After an error in the block the mapping is only released, never closed, and the error passes on."""
    reader = gguf.GGUFReader(path, mode)
    try:
        yield reader
    except BaseException:
        reader.__dict__.clear()
        raise
    mm = reader.data._mmap
    reader.__dict__.clear()
    # Any reference beyond a lone local's are views (each references the mmap) the block kept alive.
    if sys.getrefcount(mm) != _LONE_LOCAL_REFS:
        raise AssertionError(f"{path}: views of the file outlive the gguf_reader block; copy them out")
    mm.close()


def _drop_tracebacks(exc: BaseException) -> None:
    """__traceback__ cleared on exc and every exception its __cause__ and __context__ reach (cycles included)."""
    seen, todo = set(), [exc]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        e.__traceback__ = None
        todo += [e.__cause__, e.__context__]


@contextlib.contextmanager
def raised(exc, match=None):
    """pytest.raises(exc, match=match) whose result keeps no traceback: after the block, `.value` is the exception
    with __traceback__ cleared along its __cause__ and __context__. A `pytest.raises(...) as e` keeps e's traceback,
    whose first frame is the test's, which holds e: a cycle that keeps the raising frames' objects (verify's open
    readers) alive until a garbage collection."""
    holder = types.SimpleNamespace(value=None)
    with pytest.raises(exc, match=match) as info:
        yield holder
    value = info.value
    del info  # this generator's frame is in the traceback too
    _drop_tracebacks(value)
    holder.value = value
