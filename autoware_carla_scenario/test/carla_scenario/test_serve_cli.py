"""The port and bind helpers of ``serve_cli`` and ``serve_bind``, which
``scenario-hils`` and ``detect-no-3d-model`` use (#712)."""

from __future__ import annotations

import argparse
import socket
import sys

import pytest

from autoware_carla_scenario.serve_cli import (
    check_port,
    is_loopback,
    port,
    warn_if_exposed,
)


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("::1", True),
        ("[::1]", True),
        ("::ffff:127.0.0.1", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("0.0.0.0", False),  # noqa: S104
        ("::", False),
        ("[::]", False),
        ("192.168.0.1", False),
        ("::ffff:192.168.0.1", False),
        ("example.com", False),
        ("", False),
    ],
)
def test_is_loopback(host: str, loopback: bool) -> None:
    assert is_loopback(host) is loopback


def test_the_warning_brackets_an_ipv6_address(
    capsys: pytest.CaptureFixture[str],
) -> None:
    warn_if_exposed("scenario-hils", "::", 9000, "do things")
    assert "listening on [::]:9000" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("0", "must be within 1-65535, got 0"),
        ("-1", "must be within 1-65535, got -1"),
        ("65536", "must be within 1-65535, got 65536"),
        ("abc", "expected an integer, got 'abc'"),
        ("2000.7", "expected an integer, got '2000.7'"),
    ],
)
def test_port_refuses_what_is_not_a_tcp_port(text: str, message: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        port(text)


def test_port_accepts_the_tcp_range() -> None:
    assert [port(text) for text in ("1", "2000", "65535")] == [1, 2000, 65535]


@pytest.mark.parametrize("number", [0, -1, 65536, 67536])
def test_check_port_refuses_a_number_outside_the_tcp_range(number: int) -> None:
    # The range check on its own, for a port no argparse option reads (#1781).
    with pytest.raises(ValueError, match=f"must be within 1-65535, got {number}"):
        check_port(number)


def test_check_port_returns_a_number_in_the_tcp_range() -> None:
    assert [check_port(n) for n in (1, 2000, 65535)] == [1, 2000, 65535]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# Pins of what serve_cli does, byte for byte, kept as it is when part of it
# moves into a module of its own.
# ---------------------------------------------------------------------------


def test_serve_cli_exports_the_same_names() -> None:
    from autoware_carla_scenario import serve_cli

    assert serve_cli.__all__ == [
        "check_port",
        "is_loopback",
        "port",
        "warn_if_exposed",
    ]


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        # The name, upper or lower case, with any dots at its end.
        ("localhost.", True),
        ("Localhost.", True),
        ("LOCALHOST.", True),
        ("localhost..", True),
        ("localhost.localdomain", False),
        ("x.localhost", False),
        ("[localhost]", False),
        # IPv4: all of 127.0.0.0/8, in every spelling inet_aton reads
        # (#2656), short and octal ones too.
        ("127.255.255.255", True),
        ("128.0.0.1", False),
        ("127.1", True),
        ("127.0.0.01", True),
        (" 127.0.0.1", False),
        ("127.0.0.1 ", False),
        # Brackets are stripped from either end, however many.
        ("[127.0.0.1]", True),
        ("[[::1]]", True),
        ("::1]", True),
        # IPv6: ::1 however it is written, an IPv4-mapped loopback address,
        # a scoped one; not another embedding of 127.0.0.1.
        ("0:0:0:0:0:0:0:1", True),
        ("::1%lo", True),
        ("[::ffff:127.0.0.1]", True),
        ("::ffff:7f00:1", True),
        ("::ffff:127.0.0.1%lo", True),
        ("::ffff:127.0.0.1%1", True),
        ("::ffff:0:127.0.0.1", False),
        ("::127.0.0.1", False),
        ("64:ff9b::7f00:1", False),
        ("2002:7f00:1::", False),
        ("fe80::1%eth0", False),
    ],
)
def test_is_loopback_reads_hosts_as_before(host: str, loopback: bool) -> None:
    assert is_loopback(host) is loopback


#: IPv4 literals as ``inet_aton`` reads them, and strings it does not read
#: (``None``): what binding a ``--host`` reads it as (#2656).
_IPV4_SPELLINGS: list[tuple[str, int | None]] = [
    ("0", 0),
    ("0.0", 0),
    ("0.0.0", 0),
    ("0.0.0.0", 0),  # noqa: S104
    ("00.0.0.0", 0),
    ("0x0", 0),
    ("0X0", 0),
    ("0x00000000", 0),
    ("0.0x0", 0),
    ("0x0.0x0.0x0.0x0", 0),
    ("127.0.0.1", 0x7F000001),
    ("127.1", 0x7F000001),
    ("127.0.1", 0x7F000001),
    ("0177.0.0.1", 0x7F000001),
    ("0x7f.1", 0x7F000001),
    ("0X7F.0.0.1", 0x7F000001),
    ("0x7f000001", 0x7F000001),
    ("2130706433", 0x7F000001),
    ("017700000001", 0x7F000001),
    ("127.0.0.01", 0x7F000001),
    ("127.16777215", 0x7FFFFFFF),
    ("127.0.65535", 0x7F00FFFF),
    ("1.2.3.4", 0x01020304),
    ("255.255.255.255", 0xFFFFFFFF),
    ("4294967295", 0xFFFFFFFF),
    ("0xffffffff", 0xFFFFFFFF),
    ("0xAbCdEf01", 0xABCDEF01),
    ("4294967296", None),
    ("0x100000000", None),
    ("99999999999999999999999", None),
    ("127.16777216", None),
    ("127.0.65536", None),
    ("1.2.3.256", None),
    ("256.0.0.1", None),
    ("0x100.0.0.1", None),
    ("0x", None),
    ("0X", None),
    ("0x.1", None),
    ("0xg", None),
    ("08", None),
    ("09.0.0.1", None),
    ("1.2.3.4.5", None),
    ("0.0.0.0.0", None),
    ("0.0.0.0.", None),
    ("127.0.0.1.", None),
    (".0", None),
    ("0..0", None),
    (".", None),
    ("", None),
    (" ", None),
    (" 127.0.0.1", None),
    ("+1", None),
    ("-1", None),
    ("1e3", None),
    ("\u0661", None),
    ("localhost", None),
    ("::1", None),
]


@pytest.mark.parametrize(("host", "number"), _IPV4_SPELLINGS)
def test_ipv4_number_reads_a_literal_as_inet_aton_does(
    host: str, number: int | None
) -> None:
    from autoware_carla_scenario.serve_bind import ipv4_number

    assert ipv4_number(host) == number


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="glibc's inet_aton is the reference"
)
@pytest.mark.parametrize(("host", "number"), _IPV4_SPELLINGS)
def test_the_expected_table_is_glibc_inet_aton(host: str, number: int | None) -> None:
    """The table is what glibc reads.  Not a string with a space: glibc's
    inet_aton ignores what follows one, getaddrinfo, which the bind goes
    through, does not."""
    if " " in host:
        pytest.skip("inet_aton ignores what follows a space; getaddrinfo does not")
    try:
        packed = socket.inet_aton(host)
    except (OSError, UnicodeError):
        assert number is None
    else:
        assert number == int.from_bytes(packed, "big")


@pytest.mark.parametrize(
    "host", ["127.1", "0177.0.0.1", "0x7f.1", "0x7f000001", "2130706433", "127.0x1"]
)
def test_every_spelling_of_a_loopback_address_is_loopback(
    host: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--host 127.1`` binds loopback, so it is no exposure (#2656)."""
    assert is_loopback(host)
    assert is_loopback(f"[{host}]")
    warn_if_exposed("prog", host, 1234, "edit drafts")
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "host", ["128.1", "0200.0.0.1", "0x80.1", "0x7f", "127.0.0.1.", "0x7f.", "08.1"]
)
def test_another_ipv4_spelling_is_not_loopback(host: str) -> None:
    assert not is_loopback(host)


@pytest.mark.parametrize(
    ("host", "shown"),
    [
        ("0.0.0.0", "0.0.0.0"),  # noqa: S104
        ("::", "[::]"),
        ("[::]", "[::]"),
        ("fe80::1%eth0", "[fe80::1%eth0]"),
        ("box.lan", "box.lan"),
        ("", ""),
        ("::ffff:192.168.0.1", "[::ffff:192.168.0.1]"),
    ],
)
def test_warn_if_exposed_writes_one_line_to_stderr(
    host: str, shown: str, capsys: pytest.CaptureFixture[str]
) -> None:
    warn_if_exposed("prog", host, 1234, "edit drafts")
    out, err = capsys.readouterr()
    assert out == ""
    assert err == (
        f"prog: WARNING: listening on {shown}:1234 with no authentication; "
        "anyone who can reach this port can edit drafts. Pass --host "
        "127.0.0.1 to serve this machine only.\n"
    )


def test_warn_if_exposed_takes_a_hint_of_its_own(
    capsys: pytest.CaptureFixture[str],
) -> None:
    warn_if_exposed("prog", "0.0.0.0", 1234, "edit drafts", hint="Firewall it.")
    assert capsys.readouterr().err == (
        "prog: WARNING: listening on 0.0.0.0:1234 with no authentication; "
        "anyone who can reach this port can edit drafts. Firewall it.\n"
    )


@pytest.mark.parametrize(
    "number", [True, False, 10**5000], ids=["true", "false", "huge"]
)
def test_check_port_is_number_settings_port_check(number: int) -> None:
    # One port check (#2620): a bool is no port, as number_settings refuses
    # it, and an integer too long for repr() is shown, not a str() error.
    from autoware_carla_scenario import number_settings

    assert not number_settings.is_port(number)
    with pytest.raises(ValueError, match=r"^must be within 1-65535, got "):
        check_port(number)


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "::1", "[::1]", "localhost", "LOCALHOST."]
)
def test_warn_if_exposed_says_nothing_of_loopback(
    host: str, capsys: pytest.CaptureFixture[str]
) -> None:
    warn_if_exposed("prog", host, 1234, "edit drafts")
    assert capsys.readouterr() == ("", "")


def test_warn_if_exposed_writes_to_the_stderr_of_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    warn_if_exposed("scenario-hils", "box.lan", 9000, "read the recordings")
    assert stream.getvalue() == (
        "scenario-hils: WARNING: listening on box.lan:9000 with no authentication; "
        "anyone who can reach this port can read the recordings. Pass --host "
        "127.0.0.1 to serve this machine only.\n"
    )


@pytest.mark.parametrize(
    ("number", "message"),
    [
        (0, "must be within 1-65535, got 0"),
        (65536, "must be within 1-65535, got 65536"),
    ],
)
def test_check_port_raises_a_plain_value_error(number: int, message: str) -> None:
    with pytest.raises(ValueError) as exc:
        check_port(number)
    assert type(exc.value) is ValueError
    assert exc.value.args == (message,)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("0", "must be within 1-65535, got 0"),
        ("70000", "must be within 1-65535, got 70000"),
        ("abc", "expected an integer, got 'abc'"),
        ("", "expected an integer, got ''"),
        ("1.0", "expected an integer, got '1.0'"),
    ],
)
def test_port_raises_an_argument_type_error_without_a_cause(
    text: str, message: str
) -> None:
    with pytest.raises(argparse.ArgumentTypeError) as exc:
        port(text)
    assert exc.value.args == (message,)
    assert exc.value.__cause__ is None
    assert exc.value.__suppress_context__ is True


def test_port_reads_what_int_reads() -> None:
    assert [port(text) for text in (" 80 ", "8_080", "+443", "٨٠")] == [
        80,
        8080,
        443,
        80,
    ]
