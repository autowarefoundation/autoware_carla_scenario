"""Numpy arrays as the T4Scene contract's ``NumericArray``.

t4_scene.convert, t4_scene.live and t4_scene.sensors write every array of a
scene with :func:`numeric_array`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt
from t4scene.protobuf import common_pb2 as common
from t4scene.protobuf.arrays import array_to_proto

__all__ = ["numeric_array"]


def numeric_array(
    values: npt.ArrayLike, dtype: str, mask: Optional[npt.ArrayLike] = None
) -> common.NumericArray:
    """*values* as a ``NumericArray``: little-endian bytes of *dtype*, zeroed
    where *mask* marks them missing."""
    data = np.asarray(values, dtype=dtype)
    if mask is not None:
        missing = np.broadcast_to(np.asarray(mask, dtype=bool), data.shape)
        if missing.any():
            return array_to_proto(np.ma.MaskedArray(data, mask=missing))
    return array_to_proto(data)
