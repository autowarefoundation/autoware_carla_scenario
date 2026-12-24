"""Lanelet2 map export via the official T4Scene SDK."""

from __future__ import annotations

import hashlib

import lanelet2.core
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore, t4_scene_pb2

__all__ = [
    "CENTERLINE_INVERTED_TAG",
    "local_meters_osm",
    "resource_digest",
]

CENTERLINE_INVERTED_TAG = "devkit:centerline_inverted"


def map_resource(lanelet_map: lanelet2.core.LaneletMap) -> t4_scene_pb2.MapResource:
    """Export the full ACS map with the same registration used by the Scene."""
    data = MapData(lanelet_map, scope="full", has_elevation=True)
    return MapResourceStore().export_map(data)


def local_meters_osm(lanelet_map: lanelet2.core.LaneletMap) -> bytes:
    """Return the SDK's local-metre OSM bytes for callers that only need XML."""
    return map_resource(lanelet_map).data


def resource_digest(payload: bytes) -> str:
    """Compute the resource ID of an existing LOCAL_METERS OSM payload."""
    return hashlib.sha256(b"lanelet2-osm\0local-meters\0" + payload).hexdigest()
