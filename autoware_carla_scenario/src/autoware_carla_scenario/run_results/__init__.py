"""What runs leave on disk, read back: the cases of a session and their results.

The directories a run writes (a single run's, a multirun job's, a batch's),
the files each case leaves under its stem (:mod:`.case_paths`), the JSON
documents a batch leaves (:mod:`.cases`), and how one case compares across
sessions (:mod:`.comparison`).  Read by ``scenario-difftest`` and the
sweepers; free of heavy imports (no CARLA, no lanelet2).
"""
