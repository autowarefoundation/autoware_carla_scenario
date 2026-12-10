"""The host-path mounts the Autoware stack and the preparer share."""

from __future__ import annotations

import pytest

from autoware_carla_scenario.utils.docker_mount import split_volume, volume_args


@pytest.mark.parametrize(
    ("volume", "expected"),
    [
        ("/hf:/hf", ("/hf", "/hf")),
        ("/hf:/hf:ro", ("/hf", "/hf:ro")),
        ("hf_cache:/hf", ("hf_cache", "/hf")),
        ("~/hf:/hf", ("~/hf", "/hf")),
        ("/data/run:2024/hf:/hf", ("/data/run:2024/hf", "/hf")),
        ("/data/run:2024/hf:/hf:ro", ("/data/run:2024/hf", "/hf:ro")),
        ("/a:b:c:/d:rw", ("/a:b:c", "/d:rw")),
    ],
)
def test_a_volume_is_split_from_the_right(
    volume: str, expected: tuple[str, str]
) -> None:
    """#3260: a container path is absolute and holds no colon, so every colon
    before it is the host path's."""
    assert split_volume(volume) == expected


def test_a_split_volume_binds_what_it_was() -> None:
    assert volume_args(*split_volume("/hf:/hf:ro")) == ["--volume", "/hf:/hf:ro"]
    assert volume_args(*split_volume("/a:b:/hf:ro")) == [
        "--mount",
        "type=bind,source=/a:b,target=/hf,readonly",
    ]


def test_an_option_mount_cannot_say_is_a_value_error() -> None:
    with pytest.raises(ValueError, match=r"cannot mount /a:b: .* 'z'"):
        volume_args("/a:b", "/c:z")


@pytest.mark.parametrize("volume", ["/hf", ""])
def test_a_volume_without_a_colon_is_refused(volume: str) -> None:
    with pytest.raises(ValueError, match="is no host:container volume"):
        split_volume(volume)


def test_a_mount_source_with_a_comma_is_quoted() -> None:
    assert volume_args('/a:b,"c"', "/hf") == [
        "--mount",
        'type=bind,"source=/a:b,""c""",target=/hf',
    ]
