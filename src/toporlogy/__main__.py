"""``python -m toporlogy <command>`` (see :mod:`toporlogy.execution.cli`)."""
from toporlogy.execution.cli import main

if __name__ == "__main__":                 # not when a spawned worker process imports this module (__mp_main__)
    raise SystemExit(main())
