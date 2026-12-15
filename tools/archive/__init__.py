"""Checkpoint archival tooling.

This package exists to make M-JEPA training runs recoverable after the GPU
instance that produced them is gone.  It does three separate jobs:

``pin``        resolve and freeze the run descriptor (commit + effective config),
               and name every value the repository *cannot* supply.
``manifest``   build and verify the archive manifest (hashes, splits, seeds,
               config, metrics, environment).
``roundtrip``  prove that one checkpoint can be saved, restored in a *fresh
               process*, and re-evaluated to the same numbers.
``storage``    put an archive somewhere durable, or refuse clearly.

Nothing here trains at manuscript scale.  ``roundtrip`` is deliberately small
enough to run on CPU, because its purpose is to fail *before* a paid run starts
rather than after one finishes.
"""

__all__ = ["manifest", "pin", "roundtrip", "storage"]
