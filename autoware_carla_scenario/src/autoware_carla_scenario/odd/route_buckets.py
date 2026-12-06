"""The metres a planned route spends in each bucket of an ODD attribute.

A route's expected coverage is, for each attribute with buckets, its bucket
labels mapped to the metres the route drives in each: the two pseudo-buckets
for lanelets where the map says nothing (:data:`MISSING_BUCKET`) or where only
the run can tell the value (:data:`UNDECIDED_BUCKET`); the metres summed over
a batch of routes (:func:`add_buckets`) and put in a cover item's label order
(:func:`in_label_order`); the labels no route reaches
(:func:`unreached_labels`); and the metres rounded as a report writes them
(:func:`round_buckets`).

Kept apart from :mod:`.route` (which reads each lanelet's attribute values as
a ``dict[str, Any]`` and hands them to openodd, a Rust extension) so the
library check compiles it (docs/typecheck.md); :mod:`.route` re-exports it.
"""

from __future__ import annotations

__all__ = [
    "MISSING_BUCKET",
    "UNDECIDED_BUCKET",
    "add_buckets",
    "in_label_order",
    "round_buckets",
    "unreached_labels",
]

#: Pseudo-bucket for metres on lanelets where the map says nothing (``None``).
MISSING_BUCKET = "<missing>"
#: Pseudo-bucket for metres on lanelets where only the run can tell the value.
UNDECIDED_BUCKET = "<undecided>"


def round_buckets(
    buckets: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """*buckets* (attribute name -> bucket label -> metres) with the metres
    rounded to the millimetre, as a report writes them."""
    return {a: {k: round(v, 3) for k, v in b.items()} for a, b in buckets.items()}


def in_label_order(buckets: dict[str, float], labels: list[str]) -> dict[str, float]:
    """*buckets* (bucket label -> metres) in the order of *labels*, a cover
    item's labels, then the labels it does not name, by label."""
    order = {label: i for i, label in enumerate(labels)}
    return dict(
        sorted(buckets.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0]))
    )


def add_buckets(total: dict[str, float], buckets: dict[str, float]) -> None:
    """Add the metres of *buckets* (bucket label -> metres) to *total*'s, in
    place: a label *total* does not have yet starts at none."""
    for label, metres in buckets.items():
        total[label] = total.get(label, 0.0) + metres


def unreached_labels(
    labels: list[str], outside: set[str], reached: dict[str, float]
) -> list[str]:
    """The *labels* (a cover item's, in order) that no metres of *reached*
    (bucket label -> metres) fall in, but those the ODD rules out
    (*outside*), which are no target."""
    return [
        label
        for label in labels
        if label not in outside and reached.get(label, 0.0) <= 0.0
    ]
