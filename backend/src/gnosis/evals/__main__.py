"""Entrypoint for `python -m gnosis.evals`."""

from __future__ import annotations

import sys

from gnosis.evals.runner import main

if __name__ == "__main__":
    sys.exit(main())
