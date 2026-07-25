"""Reentrant GC guard for whole-document parses.

A document parse allocates millions of container objects (char dicts, visual
lines, soup nodes, blocks).  CPython's generational collector runs a *full*
(gen-2) collection after every ~70k allocations survive the young
generations, and each full collection scans the entire heap — including
whatever else the process has resident (caches, previously parsed documents,
imported models).  In a long-lived service that standing heap grows, so full
collections get slower and fire repeatedly *inside* every parse: measured
~15-30% of engine wall time on a warm process.

The guard raises the gen-2 threshold for the duration of a parse — young
generations keep collecting cheaply, so short-lived cyclic garbage is still
reclaimed and memory stays bounded — and runs one explicit full collection
when the outermost guard exits, so a parse's surviving cycles are freed
deterministically at a known point instead of piecemeal mid-parse.  Pure
scheduling: no object lives or dies differently in aggregate, and parse
output is unaffected.

Reentrant (an engine parse inside an ingestor parse counts depth) and
thread-safe (concurrent daemon parses share one raised window; the last one
out restores and collects).  ``WARP_GC_GUARD=0`` disables it, and a process
that has GC disabled entirely is left alone.
"""

import gc
import os
import threading
from contextlib import contextmanager

_LOCK = threading.Lock()
_DEPTH = 0
_SAVED_THRESHOLD = None
_RAISED_GEN2 = 10_000_000


def _enabled():
    return os.environ.get("WARP_GC_GUARD", "").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@contextmanager
def parse_gc_guard():
    """Defer full GC collections for the duration of a parse (see module
    docstring).  No-op when disabled or when the process runs with GC off."""
    global _DEPTH, _SAVED_THRESHOLD
    if not _enabled() or not gc.isenabled():
        yield
        return
    with _LOCK:
        _DEPTH += 1
        if _DEPTH == 1:
            _SAVED_THRESHOLD = gc.get_threshold()
            gc.set_threshold(
                _SAVED_THRESHOLD[0], _SAVED_THRESHOLD[1], _RAISED_GEN2
            )
    was_last = False
    try:
        yield
    finally:
        with _LOCK:
            _DEPTH -= 1
            if _DEPTH == 0:
                if _SAVED_THRESHOLD is not None:
                    gc.set_threshold(*_SAVED_THRESHOLD)
                    _SAVED_THRESHOLD = None
                was_last = True
        if was_last:
            # Outside the lock: a long collection must not block another
            # thread from entering its own guarded parse.
            gc.collect()
