# SPDX-License-Identifier: Apache-2.0
"""What a rule *is*, and a set of them: kept as a module so that
``from stl_driver.ruleset import Rule, RuleSet`` keeps working.

The rules are written in :mod:`stl_driver.stl`, which defines these; the
Rust core evaluates and scores them (``core/src/ruleset.rs``).
"""

from __future__ import annotations

from stl_driver.stl import Rule, RuleSet, validate_rules

__all__ = ["Rule", "RuleSet", "validate_rules"]
