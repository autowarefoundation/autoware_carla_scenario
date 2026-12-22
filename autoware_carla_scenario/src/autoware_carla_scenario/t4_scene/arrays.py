"""Numpy arrays as the T4Scene contract's ``NumericArray``.

t4_scene.convert, t4_scene.live and t4_scene.sensors write every array of a
scene with :func:`numeric_array`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from ._proto import common_pb2 as common

__all__ = ["numeric_array"]

_DTYPES = {
    "?": common.NumericArray.BOOL,
    "i8": common.NumericArray.INT64,
    "f4": common.NumericArray.FLOAT32,
    "f8": common.NumericArray.FLOAT64,
    "u1": common.NumericArray.UINT8,
}


def numeric_array(
    values: npt.ArrayLike, dtype: str, mask: Optional[npt.ArrayLike] = None
) -> common.NumericArray:
    """*values* as a ``NumericArray``: little-endian bytes of *dtype*, zeroed
    where *mask* marks them missing."""
    data = np.array(values, dtype=dtype if dtype == "?" else "<" + dtype)
    result = common.NumericArray(dtype=_DTYPES[dtype], shape=data.shape)
    if mask is not None:
        missing = np.broadcast_to(np.asarray(mask, dtype=bool), data.shape)
        if missing.any():
            data[missing] = 0
            result.mask = missing.tobytes()
    result.data = data.tobytes()
    return result
