"""Differential tests of scenario packages: ``scenario-difftest``.

Two versions of a scenario package -- two directories, or two git revisions
of one -- run the same cases on mini-carla (docs/mini_carla.md) under the
framework that runs the command, and their runs are compared case by case:
the verdict, each condition's, the elapsed time, every actor's trajectory,
the conditions' and collisions' timing and the metrics.  mini-carla is
deterministic (a case run twice logs the same ticks), so any difference is
the packages'.

* :mod:`.sides` -- what a side is (a package, a revision of one, or runs
  already made) and how it is installed for its run;
* :mod:`.runs` -- the cases of a set of runs (a batch, a multirun, a single
  run), keyed by what they ran so that the two sides' cases pair up;
* :mod:`.trajectory` -- what a trajectory log holds that is compared;
* :mod:`.compare` -- the comparison and its differences;
* :mod:`.cli` -- the command and its reports.

See ``docs/difftest.md``.
"""

from __future__ import annotations

from .compare import CaseDiff, Difference, DiffReport, Tolerances, compare_runs
from .runs import RunCase, load_runs

__all__ = [
    "CaseDiff",
    "DiffReport",
    "Difference",
    "RunCase",
    "Tolerances",
    "compare_runs",
    "load_runs",
]
