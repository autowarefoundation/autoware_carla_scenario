"""Filtering secrets out of the text a crash report keeps: the value of
every pair named like a secret in a ``repr()`` text, a log line (its
``name=value`` and ``name: value``) and a command-line argument (#2725).

Split out of :mod:`~autoware_carla_scenario.crash_report`, which re-exports
every name here: that module imports sentry_sdk, which the static check does
not compile, and these read and write text only.
"""

from __future__ import annotations

import re
import string


# sentry-sdk 2.x's ``sentry_sdk.scrubber.DEFAULT_DENYLIST`` and
# ``DEFAULT_PII_DENYLIST`` (user identity being off), as 2.75 has them; kept
# here because 3.x has no ``sentry_sdk.scrubber`` at all (#2616).  A key is
# filtered when its lowercased name is one of these exactly (#2725 adds
# ``access_key``; ``secret_key`` and the like hold ``secret`` already), or
# holds one of :data:`_DENYLIST_PARTS` anywhere.
_DENYLIST = frozenset(
    name.lower()
    for name in (
        "password", "passwd", "secret", "api_key", "apikey", "auth",
        "credentials", "mysql_pwd", "privatekey", "private_key", "token",
        "session", "csrftoken", "sessionid", "x_csrftoken", "x_forwarded_for",
        "set_cookie", "cookie", "authorization", "proxy-authorization",
        "x_api_key", "aiohttp_session", "connect.sid", "csrf_token", "csrf",
        "_csrf", "_csrf_token", "PHPSESSID", "_session", "symfony",
        "user_session", "_xsrf", "XSRF-TOKEN",
        "x_real_ip", "ip_address", "remote_addr",
        "access_key",
    )
)  # fmt: skip

#: What a key's lowercased name holds anywhere to be filtered
#: (``github_token``, ``db_password``, ``client_secret``), as the environment
#: a report keeps leaves out ``*TOKEN*``, ``*PASSWORD*``, ... (#2725).  On
#: purpose, the safe choice, so are ``tokens``, ``token_count``,
#: ``max_tokens``, ``secretary`` and ``password_file``.  Not ``key``, ``sid``
#: or ``auth``, which are filtered only as the whole name: ``lane_key``,
#: ``inside`` and ``author`` are no secrets (:func:`~autoware_carla_scenario.crash_report._locals_option`).
_DENYLIST_PARTS = ("token", "password", "passwd", "secret", "credential")

#: A name and what binds a value to it in a ``repr()`` text: a dict's
#: ``'name': `` or ``"name": `` (group 2), or a dataclass's or a call's
#: ``name=`` (group 3; not ``==``).  A Hydra dict's unquoted key is found
#: by :func:`_hydra_keys`.
_REPR_NAME = re.compile(
    r"""(['"])([A-Za-z_][\w.-]*)\1[ \t]*:[ \t]*|\b([A-Za-z_]\w*)=(?!=)"""
)
_OPENING = {"{": "}", "[": "]", "(": ")"}
_FILTERED = "[Filtered]"


def _name_is_secret(name: str) -> bool:
    """Whether the name *name* is named like a secret: lowercased, it is one
    of :data:`_DENYLIST`, or holds one of :data:`_DENYLIST_PARTS`."""
    lowered = name.lower()
    return lowered in _DENYLIST or any(part in lowered for part in _DENYLIST_PARTS)


#: The prefixes of a string literal, lowercased: ``b'...'``, ``rb'...'``.
_STRING_PREFIXES = frozenset(("b", "r", "u", "f", "br", "rb", "fr", "rf"))


def _string_prefix_length(text: str, start: int) -> int:
    """The length of the prefix (``b``, ``rb``, ``u``, ... in any case) of
    the string literal that starts at *start* of *text*, such as the
    ``repr()`` of a ``bytes`` (``b'...'``); 0 when none starts there."""
    n = len(text)
    i = start
    while i < n and i - start < 2 and text[i] in "bBrRuUfF":
        i += 1
    if (
        i > start
        and i < n
        and text[i] in "'\""
        and text[start:i].lower() in _STRING_PREFIXES
    ):
        return i - start
    return 0


def _value_end(text: str, start: int, stop: int = -1) -> int:
    """Where the value that starts at *start* of a ``repr()`` text ends: a
    quoted string, prefixed or not (``b'...'``, :func:`_string_prefix_length`),
    at its closing quote; anything else -- a number, ``None``,
    ``Inner(a='b')``, ``{...}``, ``[...]`` -- at the next ``,``, closing
    bracket, quote or white space outside the brackets it opens (the quotes
    inside those skipped); never past *stop*, when given."""
    n = len(text) if stop < 0 else stop
    opening = start + _string_prefix_length(text, start)
    if opening < n and text[opening] in "'\"":
        quote = text[opening]
        i = opening + 1
        while i < n:
            if text[i] == "\\":
                i += 1
            elif text[i] == quote and (i + 1 == n or text[i + 1] in ",}]) \t\n"):
                return i + 1
            i += 1
        # Unclosed (a quote in it, or cut short by the SDK): to the next
        # ``, `` rather than eat the pairs after it.
        boundary = text.find(", ", start, n)
        return n if boundary < 0 else boundary
    depth = 0
    quote = ""
    i = start
    while i < n:
        c = text[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = ""
        elif depth > 0 and c in "'\"":
            quote = c
        elif c in _OPENING:
            depth += 1
        elif c in "}])":
            if depth == 0:
                return i
            depth -= 1
        elif depth == 0 and (c in ",'\"" or c.isspace()):
            return i
        i += 1
    return n


def _escaped_quote_end(text: str, start: int, stop: int) -> int:
    """Where the value that starts at *start* of *text* with an escaped
    quote ends, the Hydra value quoted within a quoted text: a JSON dump's
    ``\\"...\\"``, a ``repr()``'s ``\\'...\\'``.  At the quote that closes it,
    read from the text's escapes (``\\\\`` a ``\\``, ``\\"`` a ``"``) and then
    from Hydra's (a ``\\`` escaping the character after it), so a quote the
    value holds, ``\\\\\\"``, does not end it; unclosed, at *stop*."""
    quote = text[start + 1]
    escaped = False
    i = start + 2
    while i < stop:
        step = 2 if text[i] == "\\" and i + 1 < stop else 1
        char = text[i + step - 1]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == quote:
            return i + step
        i += step
    return stop


def _past_blanks(text: str, i: int, stop: int) -> int:
    """Where the run of spaces and tabs from *i* of *text* ends, *stop* at
    most."""
    while i < stop and text[i] in " \t":
        i += 1
    return i


def _hydra_entry_follows(text: str, end: int, stop: int, enclosed: bool) -> bool:
    """Whether what follows a Hydra dict value that ends at *end* of *text*
    is what a well-formed override has there, so that end can be trusted:
    nothing (to *stop*), blanks aside; or, the key inside a bracket
    (*enclosed*), a ``,`` and the next entry's key and ``:``, or a ``}`` or
    ``]`` followed by nothing, a blank, a ``,``, a closing bracket or a
    quote.  Anything else -- ``password: p,ss9}``, ``s3cr]et9]``, a value
    of a dict never opened -- is no override Hydra takes, its value cut
    where it should not be (#3102)."""
    i = _past_blanks(text, end, stop)
    if i >= stop:
        return True
    if not enclosed:
        return False
    char = text[i]
    if char in "}]":
        return i + 1 >= stop or text[i + 1] in ",}]) \t\r\n'\"\\"
    if char != ",":
        return False
    j = _past_blanks(text, i + 1, stop)
    if j >= stop or _hydra_key_unit(text, j) == 0:
        return False
    while j < stop:
        unit = _hydra_key_unit(text, j)
        if unit > 0:
            j += unit
            continue
        after = _past_blanks(text, j, stop)
        if after < stop and _hydra_key_unit(text, after) > 0:
            j = after
            continue
        break
    j = _past_blanks(text, j, stop)
    return j < stop and text[j] == ":"


def _hydra_value_end(text: str, start: int, stop: int, enclosed: bool) -> int:
    """Where the value that starts at *start* of a Hydra dict's unquoted
    ``name: value`` ends, *stop* at most -- the line's end in log text; in
    a whole argument, whose quoted value can hold a line break (a key's
    PEM), the argument's: a quoted one as :func:`_value_end` reads it, one
    quoted with escaped quotes as :func:`_escaped_quote_end` does;
    anything else at the next ``,`` or closing bracket outside the brackets
    it opens, the white space before it kept -- Hydra takes an unquoted value
    with spaces in it (``{password: a b}``), of which :func:`_value_end`
    would filter only the first word (#3102).  A quote, bracket or
    interpolation left open runs to *stop*, and so does a value whose end is
    not followed by what a well-formed override has there
    (:func:`_hydra_entry_follows`): ``{user:root,password:my,pass}`` is no
    override Hydra takes, and its value may well be ``my,pass``.

    A character after a ``\\`` is the value's, never its end, whatever the
    ``\\`` before it: Hydra reads ``{password:abc\\,def}`` as ``abc,def``,
    and a ``repr()`` writes that ``\\`` as ``\\\\``.  An interpolation,
    ``${...}``, is the value's to its first ``}``, as Hydra's grammar reads
    it (``${x)y,z}``), a ``\\`` before it or not (``\\${x)y,z}``): no escape
    of Hydra's takes a ``$``."""
    n = stop
    end = n
    opening = start + _string_prefix_length(text, start)
    if start + 1 < n and text[start] == "\\" and text[start + 1] in "'\"":
        end = _escaped_quote_end(text, start, n)
    elif opening < n and text[opening] in "'\"":
        closed = _value_end(text, start, n)
        if closed > opening + 1 and text[closed - 1] == text[opening]:
            end = closed
        # Unclosed: Hydra closes every quote, so to the end -- which also
        # keeps a line of them from being read again and again (#3103).
    else:
        depth = 0
        quote = ""
        i = start
        while i < n:
            c = text[i]
            if quote:
                if c == "\\":
                    i += 1
                elif c == quote:
                    quote = ""
            elif c == "$" and text[i + 1 : i + 2] == "{":
                # Before the escapes: Hydra's escapes never take a `$`.
                closing = text.find("}", i + 2, n)
                if closing < 0:
                    i = n
                    break
                i = closing
            elif i > start and text[i - 1] == "\\":
                pass  # escaped, or after an escaped \\: the value's either way
            elif depth > 0 and c in "'\"":
                quote = c
            elif c in _OPENING:
                depth += 1
            elif c in "}])":
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and c == ",":
                break
            i += 1
        end = min(i, n)
        while end > start and text[end - 1] in " \t":
            end -= 1
    if end < n and not _hydra_entry_follows(text, end, n, enclosed):
        return n
    return end


def _enclosed(text: str, i: int, depth: int, at: int) -> tuple[int, int]:
    """The brackets open at *at* of *text*, counted on from *depth* at *i*
    (``{[(`` opening, ``}])`` closing, a character after a ``\\`` neither),
    and where the count stopped: read along the text once, from one place
    asked about to the next."""
    while i < at:
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if char in "{[(":
            depth += 1
        elif char in "}])" and depth > 0:
            depth -= 1
        i += 1
    return depth, i


#: The characters a ``\\`` escapes in a Hydra dict key (its grammar's
#: ``ESC``): ``\\(``, ``\\,``, ``\\:``, ``\\ ``, ``\\\\``, ...
_HYDRA_ESCAPED = frozenset("()[]{}:=, \t\\")

#: The characters, besides word characters, a Hydra dict key is made of
#: (its grammar's ``UNQUOTED_CHAR``); a ``\\`` that escapes none of
#: :data:`_HYDRA_ESCAPED` is one too.
_HYDRA_KEY_PUNCTUATION = frozenset("/+.$%*@?|-")


def _hydra_key_unit(text: str, i: int) -> int:
    """The length of the piece of a Hydra dict key at *i* of *text*: 2 for
    an escape (``\\(``), 3 for one as a ``repr()`` writes it (``\\\\(``), 1
    for a key character, 0 for none.  A ``\\`` is read as an escape whenever
    it can be, the longer first, so a key is read one way only."""
    char = text[i]
    if char == "\\":
        size = len(text)
        if (
            i + 2 < size
            and text[i + 1] == "\\"
            and text[i + 2] != "\\"
            and text[i + 2] in _HYDRA_ESCAPED
        ):
            return 3
        return 2 if i + 1 < size and text[i + 1] in _HYDRA_ESCAPED else 1
    return 1 if _is_word(char) or char in _HYDRA_KEY_PUNCTUATION else 0


def _hydra_keys(text: str) -> list[tuple[int, int, int]]:
    """The unquoted key of every Hydra dict entry in *text*, as a dict- or
    list-valued override writes it (``+db={user:root,password:hunter2}``,
    #3102), as ``(start, end, value)``: the key's start and end and where
    its value starts.  A key follows a ``{`` or a ``,`` and the white space
    after it, and is made of what Hydra's ``dictKey`` is, in any order:
    word characters, ``/+.$%*@?|-``, escapes (:data:`_HYDRA_ESCAPED`) and
    white space inside it (``{db password:...}``, ``{aws/secret_key:...}``,
    ``{\\(token:...}``); then ``:``.  A ``repr()``'s escaped tab, ``\\t``, is
    a ``\\`` and a ``t`` of it.

    In linear time: where the run of key pieces from each position ends is
    measured once, from the text's end, and a key is found once, not again
    from each ``,`` inside it (``\\,``): :func:`_hydra_key_is_secret` reads
    the names after those."""
    size = len(text)
    units = [0] * (size + 1)
    past_blank = [size] * (size + 1)
    past_key = [size] * (size + 1)
    for i in range(size - 1, -1, -1):
        past_blank[i] = past_blank[i + 1] if text[i] in " \t" else i
        unit = _hydra_key_unit(text, i)
        units[i] = unit
        if unit > 0:
            after = past_blank[min(i + unit, size)]
            more = after < size and units[after] > 0
            past_key[i] = past_key[after] if more else min(i + unit, size)
    found: list[tuple[int, int, int]] = []
    for i in range(1, size):
        if text[i - 1] not in "{,":
            continue
        start = past_blank[i]
        if start >= size or units[start] == 0:
            continue
        end = past_key[start]
        if found and found[-1][1] == end:
            continue  # the end of a key found already (after its `\,`)
        colon = past_blank[end]
        if colon < size and text[colon] == ":":
            found.append((start, end, past_blank[colon + 1]))
    return found


def _hydra_key_is_secret(key: str) -> bool:
    """Whether the Hydra dict key *key* (:func:`_hydra_keys`) is named like
    a secret: as a whole, or a part of it between characters other than
    word characters and ``-`` (``aws/secret_key``, ``db password``,
    ``x.auth``, ``\\(token``, a ``repr()``'s ``\\tauth``), as an override key
    is (:func:`_key_named_like_a_secret`); or what follows a ``\\,`` of it
    (``a\\,connect.sid``), the key Hydra's grammar would read from there
    if that ``,`` ended the entry before."""
    if _name_is_secret(key):
        return True
    plain = key.replace("\\t", " ")
    parts = re.split(r"[^\w-]+", plain) + re.split(r"[^\w.-]+", plain)
    return any(_name_is_secret(part) for part in parts if part)


def _scrub_text(text: str, whole: bool = False) -> str:
    """*text* with the value of every pair named like a secret
    (:func:`_name_is_secret`) in it ``[Filtered]``: a dict's
    ``'password': '...'`` (any quotes, any value) and a dataclass's or a
    call's ``token='...'`` or ``token=...``, and a Hydra dict's unquoted
    ``{password:...}`` (:func:`_hydra_keys`), whose key, or a part of it,
    is named like a secret (``{db.auth:...}``, :func:`_hydra_key_is_secret`;
    its value read as :func:`_hydra_value_end` does, to the line's end at
    most unless *whole*, #3102; each line's end found once, and the brackets
    open counted along the text once, so it reads in linear time).  The SDK writes a value deeper than it
    serializes, or of a type it does not walk (a dataclass, a pydantic
    model, a ``Namespace``), as its ``repr()`` (#2725)."""
    if "=" not in text and ":" not in text:
        return text
    # (start, where the value starts, name, whether a Hydra dict's key), in
    # the order they start: the repr() pairs and the Hydra keys merged.
    pairs: list[tuple[int, int, str, bool]] = []
    keys = _hydra_keys(text)
    k = 0
    for match in _REPR_NAME.finditer(text):
        while k < len(keys) and keys[k][0] < match.start():
            key_start, key_end, value = keys[k]
            pairs.append((key_start, value, text[key_start:key_end], True))
            k += 1
        name = match.group(2) or match.group(3)
        pairs.append((match.start(), match.end(), name, False))
    while k < len(keys):
        key_start, key_end, value = keys[k]
        pairs.append((key_start, value, text[key_start:key_end], True))
        k += 1
    out: list[str] = []
    pos = 0
    # The brackets open, and the line's end, as far as the text was read.
    depth = 0
    counted = 0
    line_end = -1
    for start, value, name, hydra in pairs:
        if start < pos:
            continue  # inside a value filtered already
        if hydra:
            if not _hydra_key_is_secret(name):
                continue
            depth, counted = _enclosed(text, counted, depth, start)
            stop = len(text)
            if not whole:
                if line_end < value:
                    line_end = text.find("\n", value)
                    if line_end < 0:
                        line_end = len(text)
                stop = line_end
            end = _hydra_value_end(text, value, stop, depth > 0)
        else:
            if not _name_is_secret(name):
                continue
            end = _value_end(text, value)
        out.append(text[pos:value])
        out.append(_FILTERED)
        pos = end
    if not out:
        return text
    out.append(text[pos:])
    return "".join(out)


#: The ``name: `` of a ``name: value`` in a log line (or YAML): the whole
#: run of name characters (and ``+~.-``) before the colon, matched once from
#: its start -- which keeps the scan linear on a long dotted line (#2939);
#: :func:`_log_name_is_secret` reads the names inside the run.
_LOG_NAME = re.compile(r"(?<![\w.+~-])([\w.+~-]+)[ \t]*:[ \t]+(?=\S)")
_LONGEST_DENYLISTED = max(len(name) for name in _DENYLIST)


def _log_name_is_secret(run: str) -> bool:
    """Whether a name in *run*, a run of ``[\\w.+~-]`` before a colon, is
    named like a secret, as the name of a ``name: value`` (#2725).

    A name starts at a letter or ``_`` at the run's start, or after a ``+``,
    ``~``, ``.`` or ``-`` of it, and runs to the colon (``--db.password``
    holds ``db.password`` and ``password``); it, or its last ``.``-separated
    part, is checked.  Read in linear time: a part a name holds is held by
    the longest name too, and only a short name can be one of the exact
    names of :data:`_DENYLIST`."""
    tail = re.split(r"[+~]", run)[-1]  # a name holds no + or ~
    starts = [
        i
        for i, char in enumerate(tail)
        if (char == "_" or (char.isascii() and char.isalpha()))
        and (i == 0 or tail[i - 1] in ".-")
    ]
    if not starts:
        return False
    longest = tail[starts[0] :].lower()
    if any(part in longest for part in _DENYLIST_PARTS):
        return True
    dot = tail.rfind(".")
    if dot >= starts[0] and _name_is_secret(tail[dot + 1 :]):
        return True
    # Each lowered by itself: lower() can lengthen a character (U+0130).
    return any(
        tail[i:].lower() in _DENYLIST
        for i in starts
        if len(tail) - i <= _LONGEST_DENYLISTED
    )


#: The characters a ``name=`` of a log line starts with (``[A-Za-z_]``,
#: :func:`_log_assignments`).
_LOG_NAME_FIRST = frozenset(string.ascii_letters + "_")

#: The characters a ``name=`` of a log line, after its first, is made of
#: (``[\w.\-/@]``, :func:`_log_assignments`).
_LOG_NAME_PUNCTUATION = frozenset(".-/@")

#: The characters a ``name=`` of a log line does not follow
#: (``[\w'".\-/@]``, :func:`_log_assignments`).
_LOG_NAME_NOT_AFTER = frozenset("'\".-/@")


def _is_word(char: str) -> bool:
    """Whether *char* is a ``\\w`` of :mod:`re` (a Unicode one)."""
    return char.isalnum() or char == "_"


def _log_assignments(line: str) -> list[tuple[int, int, str, str]]:
    r"""The ``name=`` of every ``name=value`` in the log line *line*: an
    override, a keyword, as ``(start, end, quote, name)``, with the quote it
    opens with, if any (``'db.password=a b'``, as ``shlex.join`` or a list's
    repr writes an override with a space in it), and the ``+``, ``~`` and
    ``-`` it starts with (``++db.password=``, ``--token=``) between the two.

    What ``re.finditer(r"(?<![\w'\".\-/@])(['\"]?)[+~-]*([A-Za-z_][\w.\-/@]*)=(?!=)",
    line)`` finds, in linear time: that pattern let a match start after each
    ``+`` or ``~`` of a run of them and scanned the rest of the run from each
    one, minutes for a line of ``+~`` (#2948).  Each run is measured once
    here, from the line's end."""
    size = len(line)
    # past_signs[i]: where the run of + ~ - from i ends; past_name[i]: where
    # the run of name characters from i ends.
    past_signs = [size] * (size + 1)
    past_name = [size] * (size + 1)
    for i in range(size - 1, -1, -1):
        char = line[i]
        past_signs[i] = past_signs[i + 1] if char in "+~-" else i
        named = _is_word(char) or char in _LOG_NAME_PUNCTUATION
        past_name[i] = past_name[i + 1] if named else i
    found: list[tuple[int, int, str, str]] = []
    start = 0
    while start < size:
        if start > 0:
            before = line[start - 1]
            if _is_word(before) or before in _LOG_NAME_NOT_AFTER:
                start += 1
                continue
        quote = line[start] if line[start] in "'\"" else ""
        name = past_signs[start + len(quote)]
        if name < size and line[name] in _LOG_NAME_FIRST:
            equals = past_name[name]
            if (
                equals < size
                and line[equals] == "="
                and line[equals + 1 : equals + 2] != "="
            ):
                found.append((start, equals + 1, quote, line[name:equals]))
                start = equals + 1
                continue
        start += 1
    return found


def _key_named_like_a_secret(key: str) -> bool:
    """Whether the override key *key*, or a ``.``- or ``/``-separated part
    of it, is named like a secret (``db.password``)."""
    return _name_is_secret(key) or any(
        _name_is_secret(part) for part in re.split(r"[./]", key)
    )


#: Where the next override of a logged line of them starts: `` name=``.
_NEXT_ASSIGN = re.compile(r"\s[+~-]*[A-Za-z_][\w.\-/@]*=")


def _scrub_log_assignments(line: str) -> str:
    """*line* with the value of every secret-named ``name=`` in it
    ``[Filtered]`` up to the next `` name=`` or the line's end; or, quoted,
    up to the closing quote."""
    out: list[str] = []
    pos = 0
    for start, name_end, quote, name in _log_assignments(line):
        if start < pos or not _key_named_like_a_secret(name):
            continue
        if quote:
            closing = line.find(quote, name_end)
            end = len(line) if closing < 0 else closing
        else:
            following = _NEXT_ASSIGN.search(line, name_end)
            end = len(line) if following is None else following.start()
        out.append(line[pos:name_end])
        out.append(_FILTERED)
        pos = end
    if not out:
        return line
    out.append(line[pos:])
    return "".join(out)


def _scrub_log_text(text: str, arguments: bool = False) -> str:
    """*text*, log lines, with every secret-named pair filtered: a
    ``name=value`` or ``repr()`` pair (:func:`_scrub_text`), and a
    ``name: value``, whose value runs to the end of the line -- what a run
    that logs its overrides or config would otherwise send (#2725).  A
    secret-named ``name=value`` runs to the next `` name=`` on the line, or
    its end: Hydra takes an unquoted value with spaces or commas in it, of
    which :func:`_scrub_text` filtered only the first word (#2937).  So does
    a ``name: value`` in a Hydra dict (``{user: root, password: ...}``):
    a value written by hand can hold a ``,`` or a ``}`` (#3102) -- but in
    *arguments*, which :func:`_scrub_argument` filtered already as Hydra
    reads them, one whose value is ``[Filtered]`` and followed by what a
    well-formed override has there (:func:`_hydra_entry_follows`) is kept
    as it is, the dict's ``}`` after it too."""
    lines: list[str] = []
    for line in _scrub_text(text).split("\n"):
        line = _scrub_log_assignments(line)
        depth = 0
        counted = 0
        for match in _LOG_NAME.finditer(line):
            if arguments and line.startswith(_FILTERED, match.end()):
                depth, counted = _enclosed(line, counted, depth, match.start())
                after = match.end() + len(_FILTERED)
                if _hydra_entry_follows(line, after, len(line), depth > 0):
                    continue
            if _log_name_is_secret(match.group(1)):
                line = line[: match.end()] + _FILTERED
                break
        lines.append(line)
    return "\n".join(lines)


#: A command-line argument that sets a value: Hydra's ``key=value``,
#: ``+key=``, ``++key=``, ``~key=``, or a ``--flag=value``; the key may be
#: dotted (``db.password``).
_ARGUMENT = re.compile(r"^([+~-]*)([A-Za-z_][\w.\-/@]*)=")


def _scrub_argument(text: str) -> str:
    """*text*, an argument or override (or a command line of them), with the
    value of every one whose key, or a ``.``-separated part of it, is named
    like a secret ``[Filtered]``: ``db.password=[Filtered]``,
    ``+api_token=[Filtered]`` (#2725); and the secret-named values of a
    dict-valued one, read whole: a quoted value can hold a line break
    (``+tls={private_key:'-----BEGIN...'}``, :func:`_hydra_value_end`,
    #3102)."""
    match = _ARGUMENT.match(text)
    if match is not None and _key_named_like_a_secret(match.group(2)):
        return match.group(0) + _FILTERED
    return _scrub_text(text, True)
