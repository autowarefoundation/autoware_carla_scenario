"""Filtering secrets out of the text a crash report keeps: the value of
every pair named like a secret in a ``repr()`` text, a log line (its
``name=value`` and ``name: value``) and a command-line argument (#2725),
and of every key named like one in a Hydra dict- or list-valued override
(#3102).

Split out of :mod:`~autoware_carla_scenario.crash_report`, which re-exports
every name here: these read and write text only, and need no sentry_sdk.
"""

from __future__ import annotations

import bisect
import re
import string


# sentry-sdk 2.x's ``sentry_sdk.scrubber.DEFAULT_DENYLIST`` and
# ``DEFAULT_PII_DENYLIST`` (user identity being off), as 2.75 has them; kept
# here because 3.x has no ``sentry_sdk.scrubber`` at all (#2616).  A key is
# filtered when its lowercased name is one of these exactly (#2725 adds
# ``access_key``; ``secret_key`` and the like hold ``secret`` already), or
# holds one of :data:`_DENYLIST_PARTS` anywhere.  Each name is listed with
# ``-`` and ``_`` alike (#3214): ``X-Api-Key`` and ``--api-key`` name the
# secret ``api_key`` does, and ``proxy_authorization`` the one
# ``proxy-authorization`` does.
_DENYLIST = frozenset(
    spelling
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
    for spelling in (
        name.lower(),
        name.lower().replace("_", "-"),
        name.lower().replace("-", "_"),
    )
)  # fmt: skip

#: What a key's lowercased name holds anywhere to be filtered
#: (``github_token``, ``db_password``, ``client_secret``), as the environment
#: a report keeps leaves out ``*TOKEN*``, ``*PASSWORD*``, ... (#2725).  On
#: purpose, the safe choice, so are ``tokens``, ``token_count``,
#: ``max_tokens``, ``secretary`` and ``password_file``.  Not ``auth``, which
#: is filtered only as the whole name (``author`` is no secret), and not
#: ``key`` or ``sid``, which are not filtered at all, not even as the whole
#: name, as sentry-sdk's list has neither: ``key`` names a dict loop's item
#: and a scenario control's config key (``controls.<measure>.key``), whose
#: diagnostics a report would lose (:func:`~autoware_carla_scenario.crash_report._locals_option`).
_DENYLIST_PARTS = ("token", "password", "passwd", "secret", "credential")

#: A name and what binds a value to it in a ``repr()`` text: a dict's
#: ``'name': `` or ``"name": `` (group 2), or a dataclass's or a call's
#: ``name=`` (group 3; not ``==``).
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


def _closing_quote(
    text: str, quote: str, first: int, scans: dict[str, tuple[int, int]] | None
) -> int:
    """Where the closing *quote* of the string whose first character is at
    *first* of *text* is, or ``len(text)`` when it has none (:func:`_value_end`).

    *scans*, when given, keeps each quote's last scan of *text* as ``(from,
    to)``, and answers from it when it covers *first*: in linear time over
    the scans of one text, not again to the end for each of many unclosed
    strings (#3103).  A scan from an earlier character reads every
    character from *first* on as a scan from *first* does -- the quote
    before *first* escapes nothing -- so the first closing quote both find
    at or after *first* is the same."""
    if scans is not None:
        scanned = scans.get(quote)
        if scanned is not None and scanned[0] <= first <= scanned[1]:
            return scanned[1]
    n = len(text)
    closing = n
    i = first
    while i < n:
        if text[i] == "\\":
            i += 1
        elif text[i] == quote and (i + 1 == n or text[i + 1] in ",}]) \t\n"):
            closing = i
            break
        i += 1
    if scans is not None:
        scans[quote] = (first, closing)
    return closing


def _value_end(
    text: str, start: int, scans: dict[str, tuple[int, int]] | None = None
) -> int:
    """Where the value that starts at *start* of a ``repr()`` text ends: a
    quoted string, prefixed or not (``b'...'``, :func:`_string_prefix_length`),
    at its closing quote; anything else -- a number, ``None``,
    ``Inner(a='b')``, ``{...}``, ``[...]`` -- at the next ``,``, closing
    bracket, quote or white space outside the brackets it opens (the quotes
    inside those skipped).  *scans*, shared by the calls on one text, keeps
    the search for closing quotes linear (:func:`_closing_quote`)."""
    n = len(text)
    opening = start + _string_prefix_length(text, start)
    if opening < n and text[opening] in "'\"":
        closing = _closing_quote(text, text[opening], opening + 1, scans)
        if closing < n:
            return closing + 1
        # Unclosed (a quote in it, or cut short by the SDK): to the next
        # ``, `` rather than eat the pairs after it.
        boundary = text.find(", ", start)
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


def _escapes_before(text: str, at: int, start: int) -> int:
    """How many ``\\`` run up to *at* of *text*, from *start* on, when
    *at* is a quote (an odd number escapes it), or 0."""
    if at >= len(text) or text[at] not in "'\"":
        return 0
    i = at
    while i > start and text[i - 1] == "\\":
        i -= 1
    return at - i


def _quote_level(escapes: int) -> int:
    """How many strings deep a quote after *escapes* ``\\`` is: 0 for
    one no ``\\`` escapes (``'`` or ``\\\\'``), 1 for one in a string
    written in a string (``\\'``, ``\\\\\\\\\\'``), 2 for
    ``\\\\\\'``, ...: a ``repr()`` writes each ``\\`` as two and
    each quote after one."""
    level = 0
    while escapes % 2:
        level += 1
        escapes //= 2
    return level


def _shell_quote_end(text: str, at: int, level: int) -> int:
    r"""Where the shell's ``'"'"'`` at *at* of *text* ends, or -1 when none
    is there: ``shlex.join``'s ``'`` inside a ``'``-quoted argument, which
    is of the value (#4012, #4014).

    A string that holds the command line escapes the pattern's quotes, each
    kind alike throughout it.  From *at* on, as each writes it (the ``'`` at
    *at* follows the same ``\`` as the other two, and maybe more: the
    value's own):

    ======================  =====================
    a shell command line    ``'"'"'``
    a ``repr()``            ``'"\'"\'``
    JSON                    ``'\"'\"'``
    JSON in JSON            ``'\\\"'\\\"'``
    JSON in a ``repr()``    ``'\\"\'\\"\'``
    a ``repr()`` in JSON    ``'\"\\'\"\\'``
    ======================  =====================

    So each ``"`` follows as many ``\`` as the other, any number, and each
    ``'`` after *at* as many as the other: ``2**level - 1`` for a value
    *level* strings deep (:func:`_quote_level`), or no more than *at*
    follows.

    Read in place, up to one ``\`` past each run after the first of its
    kind (to tell a run that is too long), and back over no more of the
    run before *at* than the ``'`` runs are long: each run of ``\`` it
    reads is next to *at* or a quote of the pattern, so the scans that call
    it for each quote stay linear."""
    if text[at] != "'":
        return -1
    size = len(text)
    i = at + 1
    runs = [-1, -1]  # the `\` before each `"`, and before each `'` after at
    for _ in range(2):
        for kind, quote in enumerate("\"'"):
            j = i
            stop = size if runs[kind] < 0 else min(size, j + runs[kind] + 1)
            while j < stop and text[j] == "\\":
                j += 1
            if runs[kind] < 0:
                runs[kind] = j - i
            if j - i != runs[kind] or j >= size or text[j] != quote:
                return -1
            i = j + 1
    escapes = runs[1]
    if escapes != (1 << level) - 1:
        # As many `\` before at, at least, as before each `'` after it.
        before = at
        while before > 0 and at - before < escapes and text[before - 1] == "\\":
            before -= 1
        if at - before < escapes:
            return -1
    return i


def _next_shell_quote(text: str, start: int) -> int:
    """Where the next shell's ``'"'"'`` of *text* from *start* is, however
    a string escapes its quotes (:func:`_shell_quote_end`), or the length
    of *text* when none is (#4014).  Each ``'`` is checked once."""
    at = text.find("'", start)
    while at >= 0:
        if _shell_quote_end(text, at, 0) >= 0:
            return at
        at = text.find("'", at + 1)
    return len(text)


def _opening_quote(text: str, at: int, floor: int) -> tuple[str, int]:
    """The quote that the ``name=`` at *at* of *text* follows, past the
    word characters and ``+~.-/@`` before the name (``'+db.password=``),
    no further back than *floor*, and how many strings deep it is
    (:func:`_quote_level`); ``("", 0)`` when none is there."""
    i = at
    while i > floor and (_is_word(text[i - 1]) or text[i - 1] in "+~.-/@"):
        i -= 1
    if i > floor and text[i - 1] in "'\"":
        return text[i - 1], _quote_level(_escapes_before(text, i - 1, floor))
    return "", 0


def _closing_quote_at_level(
    text: str,
    quote: str,
    level: int,
    first: int,
    stop: int,
    scans: dict[tuple[str, int], tuple[int, int]],
) -> int:
    """Where the first *quote* from *first* of *text* up to *stop* that is
    *level* strings deep (:func:`_quote_level`) is, or *stop*; past a
    shell's ``'"'"'`` written as deep (:func:`_shell_quote_end`).  *first*
    follows no ``\\``, so a scan from before it reads it alike: *scans*
    keeps each one as :func:`_closing_quote` does (linear over a text)."""
    scanned = scans.get((quote, level))
    if scanned is not None and scanned[0] <= first <= scanned[1]:
        return scanned[1]
    run = 0
    i = first
    closing = stop
    while i < stop:
        char = text[i]
        if char == "\\":
            run += 1
            i += 1
            continue
        # Only the shell quote as deep as the value: the line scrub skips
        # the plain '"'"' too, and filters what either reads (#4012).
        shell = _shell_quote_end(text, i, level) if char == "'" else -1
        if shell >= 0:
            i = shell  # a `\` before it is the value's own, as on a line
        elif char == quote and _quote_level(run) == level:
            closing = i
            break
        else:
            i += 1
        run = 0
    scans[(quote, level)] = (first, closing)
    return closing


#: The characters a ``\\`` escapes in a Hydra dict key (its grammar's
#: ``ESC``): ``\\(``, ``\\,``, ``\\:``, ``\\ ``, ``\\\\``, ...
_HYDRA_ESCAPED = frozenset("()[]{}:=, \t\\")

#: The characters, besides word characters, a Hydra dict key is made of
#: (its grammar's ``UNQUOTED_CHAR``); a ``\\`` that escapes none of
#: :data:`_HYDRA_ESCAPED` is one too.
_HYDRA_KEY_PUNCTUATION = frozenset("/+.$%*@?|-")


#: Where a Hydra dict key may start (:func:`_next_hydra_key`): a ``{`` or a
#: ``,``, the blanks after it, then a key character or a ``\\``.
_HYDRA_KEY_START = re.compile(r"[{,][ \t]*(?=[\w/+.$%*@?|\\-])")

#: A run of the characters of a Hydra dict key that are one piece each
#: (:func:`_hydra_key_unit`): all but ``\\`` and blanks.
_HYDRA_KEY_RUN = re.compile(r"[\w/+.$%*@?|-]+")


def _past_blanks(text: str, i: int) -> int:
    """Where the run of spaces and tabs from *i* of *text* ends."""
    size = len(text)
    while i < size and text[i] in " \t":
        i += 1
    return i


def _hydra_key_unit(text: str, i: int) -> int:
    """The length of the piece of a Hydra dict key at *i* of *text*: 2 for
    an escape (``\\(``), 3 for one as a ``repr()`` writes it (``\\\\(``), 1
    for a key character, 0 for none.  A ``\\`` is read as an escape whenever
    it can be, the longer first, so a key is read one way only."""
    char = text[i]
    size = len(text)
    if char == "\\":
        if (
            i + 2 < size
            and text[i + 1] == "\\"
            and text[i + 2] != "\\"
            and text[i + 2] in _HYDRA_ESCAPED
        ):
            return 3
        return 2 if i + 1 < size and text[i + 1] in _HYDRA_ESCAPED else 1
    return 1 if _is_word(char) or char in _HYDRA_KEY_PUNCTUATION else 0


def _next_hydra_key(text: str, i: int) -> tuple[int, int, int, int]:
    """The next unquoted key of a Hydra dict entry in *text* from *i*, as a
    dict- or list-valued override writes it (``+db={user:root,password:x}``,
    #3102), as ``(start, end, value, resume)``: the key's start and end,
    where its value starts and where to look for the next one; ``start`` is
    -1 when there is none.  A key follows a ``{`` or a ``,`` and the blanks
    after it, and is made of what Hydra's ``dictKey`` is, in any order: word
    characters, ``/+.$%*@?|-``, escapes (:data:`_HYDRA_ESCAPED`, also as a
    ``repr()`` writes them) and blanks inside it (``{db password:...}``,
    ``{aws/secret_key:...}``, ``{\\(token:...}``); then ``:``.  Quotes,
    interpolations and values are not read: a key inside a value is found
    too, its value filtered if anything more than it should be.

    In linear time and memory: the search goes on past the key's last
    piece, so a key is read once, not again from each ``,`` inside it
    (``\\,``) -- :func:`_hydra_key_is_secret` reads the names after those.
    The ``{`` or ``,`` a key follows, and the runs of plain characters in
    it, are found by :mod:`re`, not a character at a time (#3105)."""
    size = len(text)
    while i < size:
        found = _HYDRA_KEY_START.search(text, i)
        if found is None:
            break
        start = found.end()
        end = start
        # Where the key ends if its first escaped `:` is none: Hydra reads
        # `{password\\\\:x}` as the key `password\\` (#3102).
        colon_escaped = -1
        while end < size:
            run = _HYDRA_KEY_RUN.match(text, end)
            if run is not None:
                end = run.end()
                continue
            unit = _hydra_key_unit(text, end)
            if unit > 1 and colon_escaped < 0 and text[end + unit - 1] == ":":
                colon_escaped = end + unit - 1
            if unit > 0:
                end = min(end + unit, size)
                continue
            after = _past_blanks(text, end)
            if after < size and _hydra_key_unit(text, after) > 0:
                end = after
                continue
            break
        colon = _past_blanks(text, end)
        if colon < size and text[colon] == ":":
            return start, end, _past_blanks(text, colon + 1), end
        if colon_escaped >= 0:
            value = _past_blanks(text, colon_escaped + 1)
            return start, colon_escaped, value, end
        i = end
    return -1, -1, -1, size


def _hydra_key_is_secret(key: str) -> bool:
    """Whether the Hydra dict key *key* (:func:`_next_hydra_key`) is named
    like a secret: as a whole, or a part of it between characters other
    than word characters and ``-`` (``aws/secret_key``, ``db password``,
    ``x.auth``, ``\\(token``, a ``repr()``'s ``\\tauth``), as an override key
    is (:func:`_key_named_like_a_secret`); or what follows a ``\\,`` of it
    (``a\\,connect.sid``), the key Hydra's grammar would read from there
    if that ``,`` ended the entry before."""
    if _name_is_secret(key):
        return True
    if all(_is_word(char) or char == "-" for char in key):
        return False  # one part, the whole
    plain = key.replace("\\t", " ")
    parts = re.split(r"[^\w-]+", plain) + re.split(r"[^\w.-]+", plain)
    return any(_name_is_secret(part) for part in parts if part)


def _may_name_a_secret(text: str) -> bool:
    """Whether *text* holds, lowercased, a name of :data:`_DENYLIST` or a
    part of :data:`_DENYLIST_PARTS`, as every name :func:`_name_is_secret`
    takes does: no key of it can be named like a secret otherwise."""
    lowered = text.lower()
    return any(part in lowered for part in _DENYLIST_PARTS) or any(
        name in lowered for name in _DENYLIST
    )


#: Any name of :data:`_DENYLIST` or part of :data:`_DENYLIST_PARTS`, in a
#: lowercased text: a key named like a secret holds one
#: (:func:`_may_name_a_secret`), so the search for keys skips to the ``{``
#: or ``,`` before the next (:func:`_scrub_text_lines`, #3105).
_SECRET_SUBSTRING = re.compile(
    "|".join(
        re.escape(name)
        for name in sorted(set(_DENYLIST) | set(_DENYLIST_PARTS), key=len, reverse=True)
    )
)


#: How ``shlex.join`` writes a ``'`` inside a ``'``-quoted argument.
_SHELL_QUOTE = "'\"'\"'"


def _open_quote(text: str, i: int, stop: int, rest: bool = False) -> str:
    """The quote of the string that the Hydra value from *i* of *text*
    opens and leaves open at *stop* (the line's end), or ``""``.  Only that
    value is read, up to the ``,`` or closing bracket that ends it outside
    the brackets it opens and its strings: a ``'`` or ``"`` that starts it
    or an element of it (after ``[``, ``{``, ``(``, ``,`` or ``:`` and
    blanks), up to its next quote not escaped with a ``\\``.  A shell's
    ``'"'"'`` (``shlex.join``'s ``'`` inside a ``'``-quoted argument) is
    read as one ``'``.

    With *rest*, the whole rest of the line is read, past the value's end,
    and a quote also starts a string after a blank or a ``=``: the rest of
    a line a secret value is filtered to the end of, which may hold another
    secret's value (#3105)."""
    previous = ":"
    quote = ""
    depth = 0
    openers = "[{(,: =" if rest else "[{(,:"
    while i < stop:
        char = text[i]
        if char == "'" and text.startswith(_SHELL_QUOTE, i, stop):
            i += len(_SHELL_QUOTE) - 1  # one ' of a shell-quoted argument
        if quote:
            if char == "\\":
                # An escaped quote, a shell's '"'"' too.
                i += (
                    len(_SHELL_QUOTE)
                    if text.startswith(_SHELL_QUOTE, i + 1, stop)
                    else 1
                )
            elif char == quote:
                quote = ""
                previous = char
        elif char in "'\"" and previous in openers:
            quote = char
        elif char in "[{(":
            depth += 1
            previous = char
        elif char in "]})" or char == ",":
            if depth == 0 and not rest:
                return ""  # the value ends here
            if char != "," and depth > 0:
                depth -= 1
            previous = char
        elif char != " " and char != "\t":
            previous = char
        elif rest:
            previous = " "
        i += 1
    return quote


#: The most lines a secret value goes on to after its own (#3105).
_CONTINUED_LINES = 200

#: A line of a key or token a secret value goes on over (#3105): base64
#: (also URL-safe) or hex characters only, ``=`` only as padding at its end
#: (no ``name=``), or a PEM armour line; blanks
#: around it. The trailing blanks follow only a non-empty key, so a long run
#: of blanks has one way to match, not one per split (linear time).
_BODY_LINE = re.compile(
    r"[ \t]*(?:(?:[A-Za-z0-9+/_-]+=*|-----(?:BEGIN|END) [A-Z0-9 ]+-----)[ \t]*)?"
)

#: The start of the line a secret value's quote closes on: one of
#: :data:`_BODY_LINE`, then the quote, then the line's end or a ``,``, a
#: closing bracket, a blank or a quote -- what ends a value, which the rest
#: of the line (another key, another override) follows.
_CLOSING_LINE = {
    quote: re.compile(
        r"[ \t]*(?:[A-Za-z0-9+/_-]*=*|-----(?:BEGIN|END) [A-Z0-9 ]+-----)"
        + quote
        + r"(?=[,\]}) \t'\"]|\Z)"
    )
    for quote in "'\""
}

#: The rest of a closing line left out with it: only ``,``, closing
#: brackets and blanks (:func:`_scrub_log_text`).
_CLOSERS = re.compile(r"[,\]}) \t]*")


def _continued_to(text: str, quote: str, first: int) -> int:
    """Where *quote* closes a secret value left open at the end of the line
    before *first* of *text*, or -1 when the value ends with that line, as
    before #3105.  It goes on only over lines of a key or token
    (:data:`_BODY_LINE`), up to one that starts with such a line closed by
    *quote* (:data:`_CLOSING_LINE`), :data:`_CONTINUED_LINES` lines at
    most: no prose, log line or traceback frame is one of those, so none is
    left out with the value.  What follows the quote on its line is not of
    the value  Nor a line that starts with a secret-named
    ``name=`` (``my-password-file='``), whose value it is.

    Linear over the values of one text: each reads the lines from its own
    to the first that is no key line, and the line a value starts on is
    none (it holds the quote)."""
    closing = _CLOSING_LINE[quote]
    size = len(text)
    pos = first
    for _ in range(_CONTINUED_LINES):
        end = text.find("\n", pos)
        if end < 0:
            end = size
        found = closing.match(text, pos, end)
        if found is not None:
            head = text[pos : found.end() - 1]
            # Not a name==: a key line's base64 padding (`QQSECRET2==`,
            # #4013).
            if "=" in head and any(
                head[end : end + 1] != "=" and _key_named_like_a_secret(name)
                for _, end, _, name in _log_assignments(head)
            ):
                return -1  # a secret-named name=, not a key: the value ends
            return found.end() - 1
        if end == size or not _BODY_LINE.fullmatch(text, pos, end):
            return -1
        pos = end + 1
    return -1


def _scrub_text(text: str, whole: bool = False) -> str:
    """*text* with the value of every pair named like a secret
    (:func:`_name_is_secret`) in it ``[Filtered]``: a dict's
    ``'password': '...'`` (any quotes, any value) and a dataclass's or a
    call's ``token='...'`` or ``token=...``.  The SDK writes a value deeper
    than it serializes, or of a type it does not walk (a dataclass, a
    pydantic model, a ``Namespace``), as its ``repr()`` (#2725).

    And every key named like a secret of a Hydra dict- or list-valued
    override (:func:`_next_hydra_key`, :func:`_hydra_key_is_secret`), its
    value to the end of the line -- of *text*, when *whole*, an argument:
    no end of it is read, which a value Hydra rejects, an escape or a quote
    can put in the wrong place (#3102).  What either filters is filtered:
    never less than the ``repr()`` pairs alone."""
    return _scrub_text_lines(text, whole)[0]


def _scrub_text_lines(
    text: str, whole: bool = False
) -> tuple[str, list[tuple[int, int, int]]]:
    """:func:`_scrub_text` of *text*, and the lines of it to leave out,
    each as ``(after, through, cut)``: a Hydra key's value that opens a
    quote and leaves it open at the end of its line (:func:`_open_quote`)
    runs on to the line of its closing quote, ``through``, which up to
    ``cut`` (the offset in it after the quote) with the lines between the
    ``[Filtered]`` line ``after`` and it goes (#3105) -- only
    over the lines of a key or token (:func:`_continued_to`); otherwise the
    value ends with its line and nothing is left out."""
    if "=" not in text and ":" not in text:
        return text, []
    pairs: list[tuple[int, int]] = []
    scans: dict[str, tuple[int, int]] = {}
    # (where a value starts, where its open quote closes)
    continued: list[tuple[int, int]] = []
    # The last value on a line, by the line's end, that may leave a quote
    # open there unseen: a shell-quoted repr() value's ' (shlex.join's
    # '"'"'), read as a closed string, and a secret key's value inside the
    # rest of a line another's is filtered to.  One read of each line: the
    # last value's is the one open at its end (#3105).
    last_on_line: dict[int, int] = {}
    pair_line_end = -1
    # Where the line of the last value that stopped at an escaped quote
    # ends, and the scans for quotes some strings deep (#4012).
    escape_line_end = -1
    shell_at = -1  # the next shell '"'"' from there
    level_scans: dict[tuple[str, int], tuple[int, int]] = {}
    pos = 0
    for match in _REPR_NAME.finditer(text):
        if match.start() < pos:
            continue  # inside a value filtered already
        name = match.group(2) or match.group(3)
        if not _name_is_secret(name):
            continue
        end = _value_end(text, match.end(), scans)
        escapes = _escapes_before(text, end, match.end())
        if escapes % 2 and match.group(3) is not None:
            # Stopped at an escaped quote (`\'`, `\"`).  A name= that
            # follows a quote (`'+db.password=`) is inside the string that
            # quote opens, such as an override in a list's repr() or in
            # JSON ('+db.password=a\'b"c'): its value runs on to that
            # string's closing quote on the line -- the same quote, as many
            # strings deep (`\'db.password=abc\'` inside a repr() closes at
            # `\'`) -- as a repr() or JSON string holds no line break.
            # Otherwise, or when the quote starts a shell's '"'"' (a
            # shell-quoted value's `\` and `'`, not a repr()), it ends
            # before the escape, for the line scrub to read it whole (#4012).
            if escape_line_end < end:
                escape_line_end = text.find("\n", end)
                if escape_line_end < 0:
                    escape_line_end = len(text)
            quote, level = _opening_quote(text, match.start(3), pos)
            closing = escape_line_end
            unclosed = end - escapes  # where it ends with no closing quote
            if not quote or text.startswith(_SHELL_QUOTE, end):
                pass
            elif level:
                closing = _closing_quote_at_level(
                    text, quote, level, end - escapes, escape_line_end, level_scans
                )
                if closing < escape_line_end:
                    closing -= _escapes_before(text, closing, end - escapes)
            else:
                closing = _closing_quote(text, quote, end + 1, scans)
                if shell_at < end:
                    shell_at = _next_shell_quote(text, end)
                if shell_at <= closing:
                    # A shell-quoted value, not a repr() string: its
                    # quotes are read on its line -- here, when no line
                    # scrub follows (an argument): to its closing quote, or
                    # the line's end (#4014).
                    closing = escape_line_end
                    if whole:
                        closing = _closing_quote_on_line(
                            text, quote, end, 0, escape_line_end
                        )
                        if closing < 0:
                            closing = unclosed = escape_line_end
            end = closing if closing < escape_line_end else unclosed
        elif escapes and not whole and _shell_quote_end(text, end, 0) >= 0:
            # Stopped at a shell's '"'"' whose quotes a string escapes, each
            # `'` by an even run (`\\'\"\\'\"\\'`, a repr() in JSON): it
            # ends before the run, for the line scrub to read it whole with
            # the run before it (#4014).
            end -= escapes
        pairs.append((match.end(), end))
        pos = end
        if not whole and text.startswith(_SHELL_QUOTE, match.end()):
            if pair_line_end < match.end():  # one search for each line
                pair_line_end = text.find("\n", match.end())
                if pair_line_end < 0:
                    pair_line_end = len(text)
            line_end = pair_line_end
            if end <= line_end < len(text):
                last_on_line[line_end] = match.end()
    keys: list[tuple[int, int]] = []
    size = len(text)
    lowered = text.lower()
    # Skip to the `{` or `,` before the next name a secret key holds: the
    # keys before it hold none.  Not to one after a `\` (an escape a key
    # can hold, whose reading starts before it), and not where lower()
    # changed the length, and the offsets with it (U+0130).
    skip = len(lowered) == size
    secret_at = -1
    pos = 0
    i = 0 if _may_name_a_secret(text) else size
    while True:
        if skip and secret_at < i:
            found = _SECRET_SUBSTRING.search(lowered, i)
            if found is None:
                break
            secret_at = found.start()
            before = max(text.rfind("{", i, secret_at), text.rfind(",", i, secret_at))
            if before > i and text[before - 1] != "\\":
                i = before
        start, end, value, resume = _next_hydra_key(text, i)
        if start < 0:
            break
        if start < pos and not whole and pos < size:
            if _hydra_key_is_secret(text[start:end]):
                last_on_line[pos] = value
        elif start >= pos and _hydra_key_is_secret(text[start:end]):
            stop = size
            if not whole:
                line_end = text.find("\n", value)
                if line_end >= 0:
                    stop = line_end
                    quote = _open_quote(text, value, stop, rest=True)
                    if quote:
                        closing = _continued_to(text, quote, stop + 1)
                        if closing >= 0:
                            continued.append((value, closing))
            keys.append((value, stop))
            pos = stop
        # Read on through the rest of a line a value is filtered to, for
        # the keys in it; of a whole text, past it.
        i = max(resume, pos) if whole or pos == size else resume
    for line_end, value in last_on_line.items():
        quote = _open_quote(text, value, line_end)
        if quote:
            closing = _continued_to(text, quote, line_end + 1)
            if closing >= 0:
                continued.append((value, closing))
    if not pairs and not keys:
        return text, []
    # The two, merged in order, overlapping ones as one.
    merged: list[tuple[int, int]] = []
    k = 0
    j = 0
    while j < len(pairs) or k < len(keys):
        if k >= len(keys) or (j < len(pairs) and pairs[j][0] <= keys[k][0]):
            span = pairs[j]
            j += 1
        else:
            span = keys[k]
            k += 1
        if merged and span[0] < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], span[1]))
        else:
            merged.append(span)
    out: list[str] = []
    # Where each [Filtered] starts in the text written.
    written: list[int] = []
    pos = 0
    length = 0
    for first, last in merged:
        out.append(text[pos:first])
        length += first - pos
        written.append(length)
        out.append(_FILTERED)
        length += len(_FILTERED)
        pos = last
    out.append(text[pos:])
    scrubbed = "".join(out)
    if not continued:
        return scrubbed, []
    firsts = [first for first, _ in merged]

    def moved(at: int) -> int:
        """Where *at* of *text* is in *scrubbed*: a filtered one at its
        ``[Filtered]``."""
        index = bisect.bisect_right(firsts, at) - 1
        if index < 0:
            return at
        first, last = merged[index]
        if at < last:
            return written[index]
        return written[index] + len(_FILTERED) + at - last

    breaks = [found.start() for found in re.finditer("\n", scrubbed)]
    left_out: list[tuple[int, int, int]] = []
    for value, closing in continued:
        index = bisect.bisect_right(firsts, closing) - 1
        if index >= 0 and closing < merged[index][1]:
            continue  # its quote is of a value filtered: the value goes on
        after = bisect.bisect_left(breaks, moved(value))
        cut = moved(closing + 1)
        through = bisect.bisect_left(breaks, cut)
        if through > after:
            left_out.append((after, through, cut - breaks[through - 1] - 1))
    return scrubbed, left_out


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
    A ``name==`` is one only when *name* is named like a secret
    (:func:`_key_named_like_a_secret`): the value of ``db.password==abc`` is
    ``=abc`` (#4013), while ``x==1``, a comparison, is left alone.

    What ``re.finditer(r"(?<![\w'\".\-/@])(['\"]?)[+~-]*([A-Za-z_][\w.\-/@]*)=(?!=)",
    line)`` finds, and the secret-named ``name==``, in linear time: that
    pattern let a match start after each ``+`` or ``~`` of a run of them and
    scanned the rest of the run from each one, minutes for a line of ``+~``
    (#2948).  Each run is measured once here, from the line's end, and each
    ``name==``'s name checked once, whichever sign before it a match starts
    at."""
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
    checked = -1  # the start of the last name== checked, and whether secret
    checked_secret = False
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
            if equals < size and line[equals] == "=":
                assigned = line[equals + 1 : equals + 2] != "="
                if not assigned:
                    # A name==: once for the name, from any sign before it.
                    if checked != name:
                        checked = name
                        checked_secret = _key_named_like_a_secret(line[name:equals])
                    assigned = checked_secret
                if assigned:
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


def _find_quote(line: str, quote: str, start: int) -> int:
    """Where *quote* is next in *line* from *start*, or -1: not at a
    shell's ``'"'"'`` (``shlex.join``'s ``'`` inside a ``'``-quoted
    argument), which is of the value (#3105)."""
    found = line.find(quote, start)
    while quote == "'" and found >= 0 and line.startswith(_SHELL_QUOTE, found):
        found = line.find(quote, found + len(_SHELL_QUOTE))
    return found


def _closing_quote_on_line(
    line: str, quote: str, first: int, level: int = 0, stop: int = -1
) -> int:
    """Where the *quote* that closes the quoted value from *first* of
    *line* is, or -1 when the line has none: the first as many strings
    deep as its opening one, *level* (:func:`_quote_level`).  Not one a
    ``\\`` escapes more (a list's ``repr()`` writes a ``'`` as ``\\'`` in a
    ``'``-quoted string, JSON a ``"`` as ``\\"``), nor one of a shell's
    ``'"'"'`` (``shlex.join``'s ``'`` inside a ``'``-quoted argument),
    which are of the value (#4012); a ``\\`` before a ``'"'"'`` is the
    value's own.  Each ``\\`` escapes one character, so ``'abc\\\\'``
    closes after the escaped ``\\``, and a value opened by ``\\'`` (in a
    string in a ``repr()``) closes at ``\\'``.  With
    *stop*, *line* is read up to it only."""
    size = len(line) if stop < 0 else stop
    run = 0  # the `\` just before `i`
    i = first
    while i < size:
        char = line[i]
        if char == "\\":
            run += 1
            i += 1
            continue
        shell = -1
        if char == "'":
            shell = _shell_quote_end(line, i, 0)
            if shell < 0 and level:
                shell = _shell_quote_end(line, i, level)
        if shell >= 0:
            i = shell
        elif char == quote and _quote_level(run) == level:
            return i
        else:
            i += 1
        run = 0
    return -1


def _log_assignment_spans(
    line: str, escapes: bool = True
) -> tuple[list[tuple[int, int]], str]:
    """The value of every secret-named ``name=`` in *line*, as ``(start,
    end)`` spans: up to the next `` name=`` or the line's end; or, quoted,
    up to the closing quote (:func:`_closing_quote_on_line`, #4012) -- and
    that quote, when the line has none (``""`` otherwise): the value goes on
    to the next line (#3105).

    *escapes* false reads a quoted value as before #4012: up to its first
    quote, escaped or not, or a shell's ``'"'"'`` only when the line has no
    other (:func:`_line_spans` filters what either reading does)."""
    spans: list[tuple[int, int]] = []
    pos = 0
    open_quote = ""
    shell_from, shell_to = -1, -1
    for start, name_end, quote, name in _log_assignments(line):
        if start < pos or not _key_named_like_a_secret(name):
            continue
        if quote and escapes:
            level = _quote_level(_escapes_before(line, start, 0))
            closing = _closing_quote_on_line(line, quote, name_end, level)
            if closing < 0 and level:
                # None as deep: the string it is in ends on the line.
                closing = _closing_quote_on_line(line, quote, name_end)
            end = len(line) if closing < 0 else closing
            if closing < 0:
                open_quote = quote
        elif quote:
            closing = line.find(quote, name_end)
            if quote == "'" and closing >= 0:
                # A shell's '"'"' is of the value: none but those, it goes
                # on.  The search is kept: a later one from before its end
                # finds the same (linear over the line).
                if not shell_from <= name_end <= shell_to:
                    shell_from = name_end
                    shell_to = _find_quote(line, quote, name_end)
                    if shell_to < 0:
                        shell_to = len(line)
                if shell_to == len(line):
                    closing = -1
            end = len(line) if closing < 0 else closing
            if closing < 0:
                open_quote = quote
        else:
            following = _NEXT_ASSIGN.search(line, name_end)
            end = len(line) if following is None else following.start()
            if following is None:
                open_quote = _open_quote(line, name_end, end, rest=True)
        spans.append((name_end, end))
        pos = end
    return spans, open_quote


def _merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """*spans* (``(start, end)``) in order, those that overlap or touch as
    one: each a ``[Filtered]`` of :func:`_render`."""
    merged: list[tuple[int, int]] = []
    for first, last in sorted(spans):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def _render(line: str, spans: list[tuple[int, int]]) -> str:
    """*line* with each of *spans* (``(start, end)``) ``[Filtered]``, the
    ones that overlap or touch as one (:func:`_merged`)."""
    out: list[str] = []
    pos = 0
    for first, last in _merged(spans):
        out.append(line[pos:first])
        out.append(_FILTERED)
        pos = last
    out.append(line[pos:])
    return "".join(out)


def _log_name_span(line: str) -> tuple[int, str] | None:
    """Where the value of the first secret-named ``name: `` of *line*
    (:data:`_LOG_NAME`) starts -- it runs to the line's end -- and the quote
    it leaves open there (:func:`_open_quote`); ``None`` when there is none."""
    for match in _LOG_NAME.finditer(line):
        if _log_name_is_secret(match.group(1)):
            return match.end(), _open_quote(line, match.end(), len(line), rest=True)
    return None


def _line_spans(line: str) -> tuple[list[tuple[int, int]], list[str]]:
    """What the line scrub before #3088 filters in *line*, as spans of it,
    and the quotes it leaves open at its end: the secret-named ``name=``
    values (:func:`_log_assignment_spans`), then the first secret-named
    ``name: `` of the line they leave, to its end."""
    spans, quote = _log_assignment_spans(line)
    readings = [(spans, quote)]
    if "\\" in line or _SHELL_QUOTE in line:
        # The reading before #4012 too, which ends a quoted value at an
        # escaped quote or a shell's '"'"': what it filters, a `name: `
        # after that quote's, is filtered as well -- never less than
        # before (#4012).  The two differ only on such a line.
        before = _log_assignment_spans(line, escapes=False)
        if before != readings[0]:
            readings.append(before)
    found_spans: list[tuple[int, int]] = []
    quotes: list[str] = []
    for reading, opened in readings:
        found_spans.extend(reading)
        if opened and opened not in quotes:
            quotes.append(opened)
        rewritten = _render(line, reading) if reading else line
        found = _log_name_span(rewritten)
        if found is not None:
            at, opening = found
            # Back to where `at` is in `line`: never inside a `[Filtered]`,
            # as `at` follows the blank after a `:`, and a `[Filtered]` a `=`.
            shift = 0
            for first, last in reading:
                if first - shift >= at:
                    break
                shift += last - first - len(_FILTERED)
            found_spans.append((at + shift, len(line)))
            if opening and opening not in quotes:
                quotes.append(opening)
    return found_spans, quotes


def _may_start_a_name(line: str, i: int) -> bool:
    """Whether :func:`_log_assignments` may start a ``name=`` (or the quote
    before one) at *i* of *line*: after no ``[\\w'".\\-/@]``."""
    return i == 0 or not (_is_word(line[i - 1]) or line[i - 1] in _LOG_NAME_NOT_AFTER)


#: Where a ``name=`` may start that the scrub before #3088 starts none at
#: (:func:`_glued_spans`): after a quote, an ``...``, an escaped ``\n``, a
#: non-ASCII letter (a word character) or a byte escaped as a ``bytes``'
#: ``repr()`` writes it (``\xe9``), and the ``+``, ``~`` and ``-`` after it.
_GLUED_NAME = re.compile(
    r"""(?:(?<=['"])|(?<=\.\.\.)|(?<=\\n)|(?<=[^\W\x00-\x7f])|(?<=\\x[0-9a-fA-F]{2}))"""
    r"""[+~-]*[A-Za-z_]"""
)

#: The rest of a ``name=``'s name (:data:`_NEXT_ASSIGN`).
_NAME_REST = re.compile(r"[\w.\-/@]*")


#: What ends a URL's authority (``user:password@host``) in any form a
#: scrubbed text is sent in: what ends it in
#: :func:`~autoware_carla_scenario.maps.source.redacted_url`, but for the
#: line breaks and tabs, which a ``repr()`` written after writes as
#: ``\\n`` and ``\\t``.
_URL_END = re.compile(r"[/?# '\"<>]")


def _urls(text: str) -> list[tuple[int, int]]:
    """Where each ``scheme://authority`` of *text* is, from its scheme
    through the character that ends its authority (:data:`_URL_END`), as
    ``(start, end)`` spans in order, those that overlap or touch as one:
    what :func:`~autoware_carla_scenario.maps.source.redacted_url` reads to
    redact a URL's credentials after the scrub, whichever ``://`` it reads
    from -- one inside an authority that ends at a line break when sent
    too.  In linear time: an authority ends at the next ``://`` at the
    latest."""
    urls: list[tuple[int, int]] = []
    mark = text.find("://")
    while mark >= 0:
        start = mark
        while start > 0 and (text[start - 1].isalnum() or text[start - 1] in "+.-"):
            start -= 1
        found = _URL_END.search(text, mark + 3)
        end = len(text) if found is None else found.end()
        if urls and urls[-1][1] >= start:
            urls[-1] = (urls[-1][0], max(urls[-1][1], end))
        else:
            urls.append((start, end))
        mark = text.find("://", mark + 1)
    return urls


def _in_line(
    ranges: list[tuple[int, int]], spans: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Where each of *ranges*, in order, of a line rendered with *spans*
    (:func:`_merged`) is in the line: a ``[Filtered]`` in one stands for its
    whole span.  In linear time, one walk over both."""
    found: list[tuple[int, int]] = []
    shift = 0  # how much longer the rendered line is up to `spans[k]`
    k = 0

    def at(offset: int, end: bool) -> int:
        nonlocal shift, k
        while k < len(spans) and offset > spans[k][0] + shift:
            first, last = spans[k]
            if offset < first + shift + len(_FILTERED):
                return last if end else first
            shift += len(_FILTERED) - (last - first)
            k += 1
        return offset - shift

    for start, end in ranges:
        found.append((at(start, False), at(end, True)))
    return found


def _clear_of(first: int, last: int, urls: list[tuple[int, int]], at: int = 0) -> int:
    """Where a span of a line from *first* to *last* has to end so that it
    holds nothing of *urls* (:func:`_urls`, spans of the line, from the
    one at *at*, the first that may end after *first*): *last*, or where
    the first it would reach starts; -1 when it starts inside one -- an
    empty span, which writes a ``[Filtered]`` at *first*, too."""
    while at < len(urls) and urls[at][1] <= first:
        at += 1
    if at < len(urls) and urls[at][0] < max(last, first + 1):
        return urls[at][0] if urls[at][0] > first else -1
    return last


def _glued_spans(
    line: str, urls: list[tuple[int, int]]
) -> tuple[list[tuple[int, int]], list[str]]:
    """What the line scrub filters in *line* besides :func:`_line_spans`
    (#3088), as spans and open quotes: the value of a secret-named
    ``name=`` (or ``name==``, #4013) glued to a quote, an ``...``, an escaped ``\\n`` or a
    non-ASCII letter (:data:`_GLUED_NAME`: ``x'auth=``, ``'x'...password=``,
    ``a=1\\napi_key=``, ``épassword=``), up to the next `` name=`` or the
    line's end; and of the first secret-named ``name: `` of the line, to its
    end, wherever it is -- inside a value filtered up to a `` name=`` too
    (``password=x secret: key=...``).

    No value holds anything of *urls* (:func:`_urls`, spans of *line*): one
    that would ends where the first starts, and one that would start inside
    one is not filtered.  The credentials of a URL are redacted after the
    scrub, and would not be, the URL cut (#3088).

    In linear time: the names that start in one run of name characters end
    at the same ``=``, which is found once; the first is checked whole, and
    of each after it (after a non-ASCII letter of it) only what the first
    does not hold: the name itself and its first ``.``- or ``/``-separated
    part, when short enough to be one of :data:`_DENYLIST`."""
    spans: list[tuple[int, int]] = []
    quotes: list[str] = []
    at = 0  # the first of `urls` that may end after a value from here on
    following: re.Match[str] | None = None
    searched = -1  # where `following` was searched from
    pos = 0
    run_end = -1
    for match in _GLUED_NAME.finditer(line):
        start = match.end() - 1
        if start < pos:
            continue  # inside a value filtered already
        opening = match.start() - 1
        if opening >= 0 and line[opening] in "'\"" and _may_start_a_name(line, opening):
            continue  # a quoted name= :func:`_log_assignments` finds
        first = start >= run_end
        if first:
            run = _NAME_REST.match(line, match.end())
            run_end = match.end() if run is None else run.end()
        if line[run_end : run_end + 1] != "=":
            continue
        if first or run_end - start <= _LONGEST_DENYLISTED:
            secret = _key_named_like_a_secret(line[start:run_end])
        else:
            parts = re.split(r"[./]", line[start : start + _LONGEST_DENYLISTED + 1])
            secret = len(parts) > 1 and _name_is_secret(parts[0])
        if not secret:
            continue  # a name= or a comparison, name==: only a secret's (#4013)
        if searched < 0 or (following is not None and following.start() < run_end + 1):
            # The first `` name=`` from a position is the one from any before
            # it, unless before it: searched again only then, in linear time
            # though a value cut before a URL leaves the rest to be read.
            following = _NEXT_ASSIGN.search(line, run_end + 1)
            searched = run_end + 1
        end = len(line) if following is None else following.start()
        while at < len(urls) and urls[at][1] <= run_end + 1:
            at += 1
        clear = _clear_of(run_end + 1, end, urls, at)
        if clear < 0:
            continue  # starts inside a URL
        if clear < end:
            while clear > run_end + 1 and line[clear - 1] in " \t":
                clear -= 1  # the blanks before the URL kept
        pos = clear
        spans.append((run_end + 1, pos))
        if following is None and clear == end:
            quote = _open_quote(line, run_end + 1, pos, rest=True)
            if quote:
                quotes.append(quote)
    found = _log_name_span(line)
    if found is not None:
        clear = _clear_of(found[0], len(line), urls)
        if clear >= 0:
            spans.append((found[0], clear))
        if found[1] and clear == len(line):
            quotes.append(found[1])
    return spans, quotes


def _line_urls(
    urls: list[tuple[int, int]], at: int, start: int, end: int
) -> tuple[list[tuple[int, int]], int]:
    """The spans of *urls* (:func:`_urls`, from the one at *at*) in the
    line from *start* to *end* of their text, as spans of the line -- one
    that goes on from or over a line break, up to the line's start or
    end -- and the first that may reach a line after it."""
    while at < len(urls) and urls[at][1] <= start:
        at += 1
    reach = at
    while reach < len(urls) and urls[reach][0] <= end:
        reach += 1
    return [
        (max(first - start, 0), min(last - start, end - start))
        for first, last in urls[at:reach]
    ], at


def _glued_filtered(text: str) -> str:
    """*text*, sent as it is, with what :func:`_glued_spans` filters on each
    of its lines ``[Filtered]``, and nothing else changed: never anything of
    a URL (:func:`_urls`), whose credentials were redacted.  For a text
    whose scrub before #3088 is all done, such as ``config.yaml`` once
    written, cut and redacted as before: it then sends no more than before,
    whatever the text is (#3088).  A value that is a ``[Filtered]`` already,
    quoted or not, is kept as it is: ``password: '[Filtered]'`` stays YAML."""
    urls = _urls(text) if "://" in text else []
    at = 0
    start = 0
    lines = text.split("\n")
    for index, line in enumerate(lines):
        end = start + len(line)
        inline, at = _line_urls(urls, at, start, end)
        spans = [
            (first, last)
            for first, last in _glued_spans(line, inline)[0]
            if line[first:last].strip(" \t'\"") != _FILTERED
        ]
        if spans:
            lines[index] = _render(line, spans)
        start = end + 1
    return "\n".join(lines)


def _secret_named_before(text: str, at: int) -> bool:
    """Whether a secret-named ``name=`` (:func:`_key_named_like_a_secret`)
    ends just before *at* of *text*, the ``+``, ``~`` and ``-`` before it
    left out.  Reads back only over the name: linear over the ``[Filtered]``
    of a text, as no name holds a ``]``."""
    if at == 0 or text[at - 1] != "=":
        return False
    start = at - 1
    while start > 0 and (_is_word(text[start - 1]) or text[start - 1] in ".-/@"):
        start -= 1
    return _key_named_like_a_secret(text[start : at - 1].lstrip("+~-"))


def _next_override(text: str, pos: int, stop: int) -> int:
    """Where the next override of *text* from *pos* to *stop* starts, at the
    blank before it, or *stop*: the next `` name=`` (:data:`_NEXT_ASSIGN`)
    but a `` name==`` of a name named like no secret, a comparison.  In
    linear time: each search goes on from after the one before."""
    found = _NEXT_ASSIGN.search(text, pos, stop)
    while found is not None:
        equals = found.end()
        if text[equals : equals + 1] != "=":
            return found.start()
        name = text[found.start() + 1 : equals - 1].lstrip("+~-")
        if _key_named_like_a_secret(name):
            return found.start()
        found = _NEXT_ASSIGN.search(text, equals, stop)
    return stop


def _past_comparisons(text: str) -> str:
    """*text*, scrubbed, with the value of each secret-named ``name=`` that
    the scrub ended at a `` name==`` comparison of a name named like no
    secret (``db.password=[Filtered] b==c``) filtered on to the next
    `` name=`` that is no such comparison, or its line's end: as a secret's
    value may hold one (``db.password=a b==c``), and a comparison after it
    (``assert a==b``) is filtered with it (#4028).  A secret-named
    `` token==`` still ends it, filtered itself (#4013).

    It only takes characters out, each the next to a ``[Filtered]``, so it
    sends nothing more: what the scrub reads -- where a value ends, the
    quotes it leaves open, the lines it leaves out -- is as before.  Never
    anything of a URL (:func:`_urls`), whose credentials are redacted after:
    a value stops where one starts, and none is filtered that starts inside
    one, and whitespace is kept before one: its own, or else the comparison's
    (the value's first).  A quoted value is one as well, its quotes filtered
    with it (``password="a b" x==1``).  In linear time: each value is read
    from its ``[Filtered]`` on, up to the next, and the next override is
    searched for once from a part of the line, though a value cut before a
    URL leaves the rest to be read."""
    if "==" not in text or _FILTERED not in text:
        return text
    urls = _urls(text) if "://" in text else []
    at = 0  # the first of `urls` that may end after a value from here on
    out: list[str] = []
    pos = 0
    searched, following = -1, -1  # the last search for the next override
    line_end = -1  # where the line of the value ends
    found = text.find(_FILTERED)
    while found >= 0:
        value = found + len(_FILTERED)
        next_found = text.find(_FILTERED, value)
        if value > line_end:
            # Searched once a line: linear over one with many values.
            line_end = text.find("\n", value)
            if line_end < 0:
                line_end = len(text)
        comparison = _NEXT_ASSIGN.match(text, value, line_end)
        if (
            comparison is not None
            and text[comparison.end() : comparison.end() + 1] == "="
            and not _key_named_like_a_secret(
                text[value + 1 : comparison.end() - 1].lstrip("+~-")
            )
            and _secret_named_before(text, found)
        ):
            if not searched <= comparison.end() <= following:
                # The first override from a position is the one from any
                # before it, unless before it.
                searched = comparison.end()
                following = _next_override(text, searched, line_end)
            end = following
            while at < len(urls) and urls[at][1] <= value:
                at += 1
            clear = _clear_of(value, end, urls, at)
            if 0 <= clear < end:
                while clear > value and text[clear - 1] in " \t":
                    clear -= 1  # the blanks before the URL kept
            if clear > value:
                # No blank before a URL the value stops at: the whitespace
                # before the comparison (the value's own first) is kept.
                keep = clear < end and text[clear] not in " \t"
                out.append(text[pos : value + keep])
                pos = clear
                if next_found >= 0 and next_found < clear:
                    next_found = text.find(_FILTERED, clear)
        found = next_found
    out.append(text[pos:])
    return "".join(out)


#: What may follow the quote that closes a YAML flow scalar on its line:
#: blanks, then a ``,``, a closing bracket, or the line's end.
_FLOW_SCALAR_END = re.compile(r"[ \t]*(?:[,\]})]|$)", re.MULTILINE)


def _past_doubled_quotes(text: str) -> str:
    """*text*, scrubbed, with the value of each secret-named ``name=`` that
    a ``'`` opens before its name and the scrub ended at the first ``'`` of
    a YAML doubled ``''`` (``'++api_token=[Filtered]''b', x=1``) filtered
    on to its closing ``'``, which is kept: a single-quoted YAML scalar
    holds a ``'`` as ``''``, as a YAML list of overrides writes ``a'b``
    (#4035).  The closing ``'`` is the first not doubled on the value's
    line, and must end a YAML flow scalar or precede another override;
    otherwise the value is left as it is, as is one whose ``'`` a ``\\``
    escapes, a string's in a list's ``repr()``, whose ``''`` ends two
    strings.  A ``"`` and a doubled ``""`` are read the same way
    (``"++api_token=[Filtered]""b", x=1``, #4037).

    It only takes characters out, each the next to a ``[Filtered]``, so it
    sends nothing more: the scrub is read before it as it was.  In linear
    time: a value is read once, up to its closing quote, and values before
    a quote already found to close nothing are skipped (``read_to``, one
    for each quote)."""
    if _FILTERED not in text or ("''" not in text and '""' not in text):
        return text
    out: list[str] = []
    pos = 0
    line_end = -1  # where the line of the value ends
    # Where a value read before it, kept, was read to, for each quote.
    read_to = {"'": -1, '"': -1}
    found = text.find(_FILTERED)
    while found >= 0:
        value = found + len(_FILTERED)
        if value > line_end:
            line_end = text.find("\n", value)
            if line_end < 0:
                line_end = len(text)
        mark = text[value : value + 1]
        quote = -1
        if (
            mark in read_to
            and value >= read_to[mark]
            and text.startswith(mark, value + 1)
        ):
            quote = _quote_at_secret_name(text, found)
        # Not a quote a `\` escapes: a string's in a list's `repr()`,
        # `['... \'password=a\'', 'x=1']`, whose `''` closes two strings.
        if (
            quote >= 0
            and text[quote] == mark
            and (quote == 0 or text[quote - 1] != "\\")
        ):
            closing = text.find(mark, value + 2, line_end)
            while closing >= 0 and text.startswith(mark, closing + 1):
                closing = text.find(mark, closing + 2, line_end)
            if closing < 0:
                read_to[mark] = line_end
            elif (
                _FLOW_SCALAR_END.match(text, closing + 1) is None
                and _NEXT_ASSIGN.match(text, closing + 1, line_end) is None
            ):
                read_to[mark] = closing
            else:
                out.append(text[pos:value])
                pos = closing
                found = text.find(_FILTERED, closing)
                continue
        found = text.find(_FILTERED, value)
    out.append(text[pos:])
    return "".join(out)


def _swallowed_quote_cuts(
    line: str, spans: list[tuple[int, int]], urls: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """What of *line* :func:`_scrub_log_text` takes out after its spans
    (*spans*, merged, each a ``[Filtered]``) when one of them holds the
    opening quote and the name of a quoted secret-named ``name=``
    (:func:`_log_assignments`) but not its closing quote: as of
    ``token=abc 'db.password=foo bar=baz'``, whose unquoted ``token=`` the
    scrub filtered to `` bar=``.  Each is the rest of that quoted value,
    from the span's end to its closing quote, read as the scrub reads one
    (:func:`_closing_quote_on_line`), which is kept, or to the line's end
    when the line does not close it (#4033); but never what a span
    filters, nor anything of *urls* (:func:`_urls`, spans of *line*), the
    blanks before one kept.

    In linear time: a value is read only from past the closing quote of
    the last one read, and a quote as many strings deep as none closes on
    the line is not looked for again at that depth."""
    cuts: list[tuple[int, int]] = []
    k = 0  # the first of `spans` that may hold the next name
    read_to = 0  # where the last value read was read to
    unclosed: set[int] = set()  # the levels no quote closes from a value
    at = 0  # the first of `urls` that may end after a cut from here on
    for start, name_end, quote, name in _log_assignments(line):
        if not quote or start < read_to:
            continue
        while k < len(spans) and spans[k][1] < name_end:
            k += 1
        if k == len(spans):
            break
        first, last = spans[k]
        if start < first or not _key_named_like_a_secret(name):
            continue
        level = _quote_level(_escapes_before(line, start, 0))
        closing = -1
        if level not in unclosed:
            closing = _closing_quote_on_line(line, quote, name_end, level)
            if closing < 0:
                unclosed.add(level)
        if closing < 0 and level:
            # None as deep: the string it is in ends on the line.
            closing = _closing_quote_on_line(line, quote, name_end)
        end = len(line) if closing < 0 else closing
        read_to = end
        # The gaps between the spans from this one on, up to `end`.
        gap = k
        while gap < len(spans) and spans[gap][1] < end:
            gap_start = spans[gap][1]
            gap += 1
            cut_end = min(spans[gap][0] if gap < len(spans) else len(line), end)
            while at < len(urls) and urls[at][1] <= gap_start:
                at += 1
            clear = _clear_of(gap_start, cut_end, urls, at)
            if clear < 0:
                break
            if clear < cut_end:
                while clear > gap_start and line[clear - 1] in " \t":
                    clear -= 1  # the blanks before the URL kept
            if clear > gap_start:
                cuts.append((gap_start, clear))
            if clear < cut_end:
                break
        if closing < 0:
            break
    return _merged(cuts)


def _render_cut(
    line: str, spans: list[tuple[int, int]], cuts: list[tuple[int, int]]
) -> str:
    """*line* rendered with *spans* (:func:`_render`), and *cuts*, spans
    of it between those, taken out."""
    out: list[str] = []
    pos = 0
    for first, last, filtered in sorted(
        [(a, b, True) for a, b in _merged(spans)] + [(a, b, False) for a, b in cuts]
    ):
        out.append(line[pos:first])
        if filtered:
            out.append(_FILTERED)
        pos = last
    out.append(line[pos:])
    return "".join(out)


def _removed_after_filtered(sent: str, candidate: str) -> str:
    """*sent*, a scrubbed text, with each of its lines that *candidate*
    differs on only by characters taken out right after a ``[Filtered]``
    of it -- the same ``[Filtered]`` in both, and the rest of the line the
    same -- as *candidate* has it: but never with anything of a URL of
    *sent* (:func:`_urls`) taken out, whose credentials are redacted after.

    So it sends nothing more than *sent*, whatever *candidate* is: it only
    takes characters out, each the next to a ``[Filtered]``, and none across
    a line break.  In linear time: each line is split and compared once."""
    if sent == candidate or _FILTERED not in sent:
        return sent
    sent_lines = sent.split("\n")
    candidate_lines = candidate.split("\n")
    if len(sent_lines) != len(candidate_lines):
        return sent
    urls = _urls(sent) if "://" in sent else []
    at = 0  # the first of `urls` that may end after a cut from here on
    start = 0  # where the line starts in `sent`
    for index, (line, other) in enumerate(
        zip(sent_lines, candidate_lines, strict=True)
    ):
        line_start = start
        start += len(line) + 1
        if line == other:
            continue
        parts = line.split(_FILTERED)
        others = other.split(_FILTERED)
        if len(parts) != len(others) or parts[0] != others[0]:
            continue
        cuts: list[tuple[int, int]] = []
        pos = line_start + len(parts[0])
        for part, kept in zip(parts[1:], others[1:], strict=True):
            pos += len(_FILTERED)
            if not part.endswith(kept):
                cuts = []
                break
            if len(part) > len(kept):
                cuts.append((pos, pos + len(part) - len(kept)))
            pos += len(part)
        clear = True
        for first, last in cuts:
            while at < len(urls) and urls[at][1] <= first:
                at += 1
            if at < len(urls) and urls[at][0] < last:
                clear = False
        if cuts and clear:
            sent_lines[index] = other
    return "\n".join(sent_lines)


def _scrub_log_text(text: str, continued: bool = True, last: bool = True) -> str:
    """*text*, log lines, with every secret-named pair filtered: a
    ``name=value`` or ``repr()`` pair (:func:`_scrub_text`), and a
    ``name: value``, whose value runs to the end of the line -- what a run
    that logs its overrides or config would otherwise send (#2725).  A
    secret-named ``name=value`` runs to the next `` name=`` on the line, or
    its end: Hydra takes an unquoted value with spaces or commas in it, of
    which :func:`_scrub_text` filtered only the first word (#2937).

    A secret-named value that opens a quote and leaves it open at the end
    of its line -- a quoted ``'name=...``, a ``name: '...``, a Hydra dict
    key's ``'...'`` (:func:`_scrub_text_lines`), such as a PEM key -- goes
    on to the line of its closing quote, when the lines up to it are those
    of a key or token (:func:`_continued_to`): those lines are left out,
    and the closing line up to its quote; the rest of it is scrubbed as a
    line of its own, unless only ``,``, closing brackets and blanks (#3105).  Otherwise the value ends with its line and no line is left
    out.  Not when *continued* is false: for a text scrubbed again after,
    whose scrub is then the same as before #3105 (:func:`~autoware_carla_scenario.crash_report._scrub_string`).

    Two passes, never less than the first alone (#3088;
    ``docs/crash_reports.md``, "Two line passes"):

    =====================  ==========================  =====================
    Pass                   Filters on a line           Decides
    =====================  ==========================  =====================
    :func:`_line_spans`    as before #3088             which lines are left
                                                       out, where a closing
                                                       line is read from
    :func:`_glued_spans`   more (glued names, inner    nothing: what only it
                           ``name: ``)                 leaves open filters
                                                       more lines
    =====================  ==========================  =====================

    The second filters nothing of a URL in what the first sends
    (:func:`_urls`), whose credentials are redacted after.  After both, a
    quoted secret value whose opening quote a ``[Filtered]`` holds is taken
    out to its closing quote (:func:`_swallowed_quote_cuts`, #4033), only
    where that takes characters out of the text sent and nothing else
    (:func:`_removed_after_filtered`).

    *last* false runs the first alone, for a text another scrub reads
    after, so that the later scrub reads what it read before.  The chains,
    each with ``last=False`` on all but its last step:

    =================================  =====================================
    Text                               Steps
    =================================  =====================================
    an unclosed ``repr()``             read back as if closed, then as one
                                       that cannot be read back
    an unread ``repr()`` on one line   as it is, then its escapes read
    ``extra["sys.argv"]``              extra data, argument, log
    ``extra["message"]``               extra data, log
    ``request`` parts, nested too      the request, then each part
    =================================  =====================================

    Every other text is scrubbed once, with *last* true; the run's
    overrides and ``repro.sh`` command went through :func:`_scrub_argument`
    before, which is as before #3088.  With *last* true, the names read
    since #4073 are filtered last (:func:`_wider_filtered`)."""
    scrubbed, left_out = _scrub_text_lines(text)
    if not continued:
        left_out = []
    lines = scrubbed.split("\n")
    # Where each line starts in `scrubbed`, for the search of a quote.
    starts = [0] * len(lines)
    for index in range(1, len(lines)):
        starts[index] = starts[index - 1] + len(lines[index - 1]) + 1
    # The line each value goes on to, and the offset in it after its quote.
    followed: dict[int, tuple[int, int]] = {}
    for after, through, cut in left_out:
        followed[after] = max((through, cut), followed.get(after, (after, 0)))

    def continued_to(
        quotes: list[str], index: int, to: tuple[int, int]
    ) -> tuple[int, int]:
        """The furthest of *to* and the lines a value left open by one of
        *quotes* at the end of line *index* goes on to, as ``(line, offset
        after its quote)``."""
        if continued and index + 1 < len(lines):
            for quote in quotes:
                closing = _continued_to(scrubbed, quote, starts[index + 1])
                if closing >= 0:
                    line_at = bisect.bisect_right(starts, closing) - 1
                    to = max(to, (line_at, closing + 1 - starts[line_at]))
        return to

    # The scrub before #3088 decides alone which lines are left out and
    # where each line is read from: the line, from where, and its spans.
    read: list[tuple[int, int, str, list[tuple[int, int]]]] = []
    skip = (-1, 0)
    for index, line in enumerate(lines):
        if index < skip[0]:
            continue  # inside a value that goes on
        cut = 0
        if index == skip[0]:
            cut = skip[1]
            line = line[cut:]  # the rest of the line a value closes on
            if _CLOSERS.fullmatch(line):
                skip = followed.get(index, skip)
                continue
        spans, quotes = _line_spans(line)
        skip = continued_to(quotes, index, followed.get(index, (index, 0)))
        read.append((index, cut, line, _merged(spans)))
    kept = [_render(line, spans) if spans else line for _, _, line, spans in read]
    if not last:
        return "\n".join(kept)
    # The new pass only filters more: of the lines read, and the lines a
    # value it alone leaves open goes on over, whole, up to that value's
    # closing quote; never anything of a URL in what the scrub before #3088
    # sends, whose credentials are redacted after (#3088).
    before = "\n".join(kept)
    urls = _urls(before) if "://" in before else []
    at = 0  # the first of `urls` that may reach this line or one after
    start = 0  # where the line starts in `before`
    glued_to = (-1, 0)  # where a value the new pass alone leaves open goes
    sent: list[str | None] = list(kept)
    # The lines whose quoted secret values a [Filtered] cut, taken out to
    # their closing quotes (:func:`_swallowed_quote_cuts`).
    swallowed: dict[int, str] = {}
    for row, (index, cut, line, spans) in enumerate(read):
        end = start + len(kept[row])
        # The URLs of the line, in it as `kept[row]`, then as `line`.
        found, at = _line_urls(urls, at, start, end)
        inline = _in_line(found, spans)
        # Whether the line, or a line break by it, holds anything of one: a
        # URL ends with the character that ends its authority, or the text,
        # never with a line break, so none that ends before the line does.
        touches = bool(found)
        more, more_quotes = _glued_spans(line, inline)
        inside = index < glued_to[0]
        if index == glued_to[0] and glued_to[1] > cut:
            if _clear_of(0, glued_to[1] - cut, inline) == glued_to[1] - cut:
                more.append((0, glued_to[1] - cut))
        glued_to = continued_to(more_quotes, index, glued_to)
        if inside and not touches:
            sent[row] = None
        elif more:
            sent[row] = _render(line, spans + more)
        if sent[row] is not None and (spans or more) and ("'" in line or '"' in line):
            final = _merged(spans + more)
            cuts = _swallowed_quote_cuts(line, final, inline)
            if cuts:
                swallowed[row] = _render_cut(line, final, cuts)
        start = end + 1
    # Last, the values the scrub ended at a comparison or a YAML `''`
    # filtered on: only characters taken out, so that it sends nothing more
    # (#4028, #4035).
    scrubbed = _past_doubled_quotes(
        _past_comparisons("\n".join(line for line in sent if line is not None))
    )
    if not swallowed:
        return _wider_filtered(scrubbed)
    # Then the rest of a quoted secret value a [Filtered] holds the opening
    # quote of, as one more step on the text sent: only characters taken
    # out of it, so that it sends nothing more (#4033).
    for row, line in swallowed.items():
        sent[row] = line
    candidate = _past_doubled_quotes(
        _past_comparisons("\n".join(line for line in sent if line is not None))
    )
    return _wider_filtered(_removed_after_filtered(scrubbed, candidate))


#: A command-line argument that sets a value: Hydra's ``key=value``,
#: ``+key=``, ``++key=``, ``~key=``, or a ``--flag=value``; the key may be
#: dotted (``db.password``).
_ARGUMENT = re.compile(r"^([+~-]*)([A-Za-z_][\w.\-/@]*)=")


def _scrub_argument(text: str, last: bool = True) -> str:
    """*text*, an argument or override (or a command line of them), with the
    value of every one whose key, or a ``.``-separated part of it, is named
    like a secret ``[Filtered]``: ``db.password=[Filtered]``,
    ``+api_token=[Filtered]`` (#2725); and, of a dict- or list-valued one,
    from the value of the first key named like a secret to the argument's
    end: ``+db={user:root,password:[Filtered]`` (:func:`_scrub_text`,
    #3102).  And, of a quoted argument in it, to that argument's closing
    quote (:func:`_quoted_values_closed`, #4031); then the value of every
    secret-named ``name: `` (:func:`_colon_values_filtered`, #4037); then
    the names read since #4073 (:func:`_wider_filtered`).

    *last* false leaves those last steps out, for an argument another scrub
    reads after (the event's), so that it reads what it read before: its
    own scrub filters those values whole already."""
    match = _ARGUMENT.match(text)
    if match is not None and _key_named_like_a_secret(match.group(2)):
        return match.group(0) + _FILTERED
    scrubbed = _scrub_text(text, whole=True)
    if not last:
        return scrubbed
    closed = _colon_values_filtered(_quoted_values_closed(scrubbed))
    return _wider_filtered(closed, argument=True)


def _quote_before_secret_name(text: str, at: int) -> str:
    """The quote just before the secret-named ``name=`` that ends just
    before *at* of *text* (:func:`_secret_named_before`), with the ``+``,
    ``~`` and ``-`` it starts with: ``'`` of ``'++api_token=``; or ``""``.
    Reads back only over the name, as :func:`_secret_named_before`."""
    quote = _quote_at_secret_name(text, at)
    return text[quote] if quote >= 0 else ""


def _quote_at_secret_name(text: str, at: int) -> int:
    """Where the quote of :func:`_quote_before_secret_name` is, or -1."""
    if not _secret_named_before(text, at):
        return -1
    start = at - 1
    while start > 0 and (_is_word(text[start - 1]) or text[start - 1] in ".-/@+~"):
        start -= 1
    if start > 0 and text[start - 1] in "'\"":
        return start - 1
    return -1


def _closing_value_quote(
    text: str, start: int, quote: str, stop: int, shell: bool = False
) -> int:
    """Where *quote* closes a quoted argument whose value is read from
    *start*, before *stop*, or -1: not at a quote escaped by a backslash
    (``repr()``, JSON, YAML), doubled (YAML's ``''``) or, a ``'``, at a
    shell's ``'"'"'`` (``shlex.join``), all of the value.  With *shell*, a
    ``'`` is read the shell's way, a ``\\`` escaping nothing: a ``\\``
    before a ``'"'"'`` is the value's (``shlex.join`` of ``c\\'SECRET``),
    as ``repr()`` never writes ``\\'"'"'``, whose ``'`` it escapes all
    (#4035)."""
    i = start
    while i < stop:
        char = text[i]
        if char == "\\" and not shell:
            i += 2
            continue
        if char == quote:
            if quote == "'" and text.startswith(_SHELL_QUOTE, i):
                i += len(_SHELL_QUOTE)
                continue
            if text.startswith(quote, i + 1):
                i += 2
                continue
            return i
        i += 1
    return -1


def _quoted_value_cuts(text: str, shell: bool) -> list[tuple[int, int]]:
    """The ``(value, closing quote)`` spans :func:`_quoted_values_closed`
    takes out of *text*, each quote read as :func:`_closing_value_quote`
    reads it with *shell* (a ``"`` only without it).  In linear time: a
    value is read once, up to its closing quote, and a line no quote closes
    from a value on is not read again for that quote."""
    cuts: list[tuple[int, int]] = []
    line_end = -1  # where the line of the value ends
    unclosed = ""  # the quotes no argument closes on that line from here
    found = text.find(_FILTERED)
    while found >= 0:
        value = found + len(_FILTERED)
        if value > line_end:
            line_end = text.find("\n", value)
            if line_end < 0:
                line_end = len(text)
            unclosed = ""
        quote = _quote_before_secret_name(text, found)
        if quote and quote not in unclosed and (quote == "'" or not shell):
            closing = _closing_value_quote(text, value, quote, line_end, shell)
            if closing < 0:
                unclosed += quote
            elif closing > value:
                cuts.append((value, closing))
                found = text.find(_FILTERED, closing)
                continue
        found = text.find(_FILTERED, value)
    return cuts


def _quoted_values_closed(text: str) -> str:
    """*text*, an argument scrubbed, with the value of each secret-named
    ``name=`` of a quoted argument in it filtered on to the argument's
    closing quote: of an argument whose value is a whole command line, as
    ``shlex.join`` or a list's ``repr()`` writes it
    (``+run.cmd=scenario '++api_token=a'"'"'b' x=1``), the scrub ended the
    secret at a quote or blank of its own (#4031).  A value whose argument
    does not close on its line is left as it is.

    What the reading before #4035 takes out is taken out, and, of a text
    with a ``\\'"'"'``, what a ``'`` read the shell's way takes out too, a
    ``\\`` of the value (:func:`_closing_value_quote`): so that it never
    takes out less.

    It only takes characters out, each the next to a ``[Filtered]``, up to
    the closing quote, which is kept: it sends nothing more.  In linear
    time: each reading is (:func:`_quoted_value_cuts`)."""
    if _FILTERED not in text:
        return text
    cuts = _quoted_value_cuts(text, shell=False)
    if "\\" + _SHELL_QUOTE in text:
        cuts += _quoted_value_cuts(text, shell=True)
    out: list[str] = []
    pos = 0
    for value, closing in _merged(cuts):
        out.append(text[pos:value])
        pos = closing
    out.append(text[pos:])
    return "".join(out)


def _colon_value_end(
    text: str, value: int, quote: str, line_end: int, shell: bool
) -> int:
    """Where the value of a ``name: `` that *quote* opens before its name
    ends, read from *value*: at its closing quote, read as
    :func:`_closing_value_quote` reads it (and, a ``'`` of a text with a
    ``\\'"'"'``, *shell*, the shell's way too: the later of the two), or
    at *line_end* when a reading closes it on no quote before it."""
    readings = [False]
    if quote == "'" and shell:
        readings.append(True)
    end = value
    for reading in readings:
        closing = _closing_value_quote(text, value, quote, line_end, reading)
        # A quote immediately after the colon can open the secret itself.
        # Treat that ambiguity as an unclosed value rather than leaking its tail.
        if closing <= value:
            return line_end
        end = max(end, closing)
    return end


def _colon_values_filtered(text: str) -> str:
    """*text*, an argument scrubbed, with the value of each secret-named
    ``name: `` in it (:data:`_LOG_NAME`, :func:`_log_name_is_secret`)
    ``[Filtered]``: an argument's (``+x='++api_token: a''b'``, #4037) to
    its closing quote, which is kept, when a quote opens just before the
    name, or to the line's end when the line does not close it; otherwise,
    as a ``name=`` value runs, to the next `` name=`` on the line
    (:func:`_next_override`) or its end.  A value that is a ``[Filtered]``
    already is left as it is.

    For ``context.json`` and ``repro.sh``, whose URLs' credentials are
    redacted before: it only puts a ``[Filtered]`` in place of characters,
    and nothing reads its result again.  In linear time: the names are
    searched for once, each from the end of the value before, as is the
    end of each value."""
    if ":" not in text:
        return text
    shell = "\\" + _SHELL_QUOTE in text
    out: list[str] = []
    pos = 0
    line_end = -1  # where the line of the value ends
    found = _LOG_NAME.search(text)
    while found is not None:
        value = found.end()
        if not _log_name_is_secret(found.group(1)) or text.startswith(_FILTERED, value):
            found = _LOG_NAME.search(text, value)
            continue
        if value > line_end:
            line_end = text.find("\n", value)
            if line_end < 0:
                line_end = len(text)
        start = found.start()
        quote = text[start - 1] if start > 0 and text[start - 1] in "'\"" else ""
        if quote:
            end = _colon_value_end(text, value, quote, line_end, shell)
        else:
            end = _next_override(text, value, line_end)
        out.append(text[pos:value] + _FILTERED)
        pos = end
        found = _LOG_NAME.search(text, end)
    out.append(text[pos:])
    return "".join(out)


# The names read since #4073, filtered after the scrub, on what it sends.
#
# Each rule below only puts a ``[Filtered]`` in place of characters of the
# scrubbed text, on one line, and never of a URL (whose credentials are
# redacted after): so the text sent holds nothing the scrub before #4073
# did not send, whatever the rules read, and that scrub's decisions -- where
# a value ends, which lines a value goes on over -- are as they were.

#: A quoted name of a ``repr()`` text: any characters but a line break
#: inside its quotes, a ``\\`` escaping the one after it (``'it\\'s'``),
#: as the name of a dict key may be any string (``'db password'``,
#: ``'aws:secret'``, ``'$password'``, #4073) -- but a quote after a ``\\``
#: opens none.  In linear time: a character is read one way only, a ``\\``
#: and what it escapes or none of those and no quote; and the quotes the
#: reading of a name passes over each follow a ``\\``, so open none: it ends
#: at the next quote that may open one, at the latest.
_QUOTED_NAME = (
    r"(?<!\\)'(?P<{0}s>(?:[^'\\\n]|\\.)*)'"
    + "|"
    + r'(?<!\\)"(?P<{0}d>(?:[^"\\\n]|\\.)*)"'
)

#: The names of a ``repr()`` text read since #4073: a dict's quoted key of
#: any characters (:data:`_QUOTED_NAME`, groups ``ks`` and ``kd``:
#: ``'db password': ``), and the first item of a pair, ``('name', ``
#: (groups ``ps`` and ``pd``): an ``OrderedDict``'s ``repr()`` before
#: Python 3.12, a list of headers (``[('Authorization', 'Bearer ...')]``).
#: Each is checked as the key of a dict is (:func:`_name_is_secret`).
_REPR_NAME_WIDE = re.compile(
    "(?:"
    + _QUOTED_NAME.format("k")
    + r")[ \t]*:[ \t]*|\([ \t]*(?:"
    + _QUOTED_NAME.format("p")
    + r")[ \t]*,[ \t]*"
)

#: :data:`_LOG_NAME`, and a ``name:`` a quote follows (``password:"..."``,
#: #4073): not a URL's ``a:b``, a time's ``12:00`` or a path's ``C:\\``.
_LOG_NAME_WIDE = re.compile(
    r"(?<![\w.+~-])([\w.+~-]+)[ \t]*:(?:[ \t]+(?=\S)|(?=['\"]))"
)

#: A ``name =`` of a log line with blanks before its ``=``, not a ``==``
#: (``password = hunter2``, as a TOML or INI parse error quotes one,
#: #4073), with the quote it opens with, if any (group 1), and its name
#: (group 2).  It starts at no sign or quote after a name character, sign
#: or quote, so each run of them is read from its start only (linear; #2948).
_SPACED_ASSIGN = re.compile(
    r"(?<![\w'\".\-/@+~])(['\"]?)[+~-]*([A-Za-z_][\w.\-/@]*)[ \t]+=(?!=)"
)

#: The most words of a ``name: `` read as one, the last (the run of
#: :data:`_LOG_NAME_WIDE`) among them: ``Secret Key``, ``Secret Access Key``
#: (#4073).
_LOG_PHRASE_WORDS = 3


def _repr_name(match: re.Match[str]) -> str:
    """The name of a match of :data:`_REPR_NAME_WIDE`, as written (its
    escapes kept)."""
    for group in ("ks", "kd", "ps", "pd"):
        name = match.group(group)
        if name is not None:
            return name
    return ""  # never: one of the groups matches


def _log_phrase_is_secret(line: str, start: int) -> bool:
    """Whether the phrase that ends with the run of a ``name: `` at *start*
    of *line* is named like a secret (#4073): the words before the run, each
    after one blank, :data:`_LOG_PHRASE_WORDS` with it at most, one of them a
    plain word -- letters and digits only, no identifier's ``_`` -- that
    holds one of :data:`_DENYLIST_PARTS`, as a dict key with it is named
    like a secret: ``Secret Key: ``, ``AWS Secret Access Key: ``, not
    ``FAILED a.py::test_tokenizer - AssertionError: ``.  In linear time over
    the ``name: `` of a line: a phrase holds no colon, so none is read for
    two of them."""
    words = []
    first = start
    for _ in range(_LOG_PHRASE_WORDS - 1):
        if first < 2 or line[first - 1] not in " \t":
            break
        word = first - 1
        while word > 0 and (_is_word(line[word - 1]) or line[word - 1] == "-"):
            word -= 1
        if word == first - 1:
            break  # two blanks, or no word before the blank
        words.append(line[word : first - 1])
        first = word
    end = start
    while end < len(line) and _is_word(line[end]):
        end += 1
    if words:
        words.append(line[start:end])
    return any(
        word.isalnum() and any(part in word.lower() for part in _DENYLIST_PARTS)
        for word in words
    )


def _wide_pair_spans(text: str) -> list[tuple[int, int]]:
    """The value of every pair of :data:`_REPR_NAME_WIDE` in *text* named
    like a secret, up to its end (:func:`_value_end`) on its line, as
    ``(start, end)`` spans; not a value that is a ``[Filtered]`` already.  A
    name named like no secret is read inside too: the search goes on from
    the character after its start (linear: each quote is still read from
    once)."""
    spans: list[tuple[int, int]] = []
    scans: dict[str, tuple[int, int]] = {}
    line_end = -1
    pos = 0
    at = 0
    while True:
        match = _REPR_NAME_WIDE.search(text, at)
        if match is None:
            break
        at = match.end()
        if match.start() < pos:
            continue  # inside a value filtered already
        if not _name_is_secret(_repr_name(match)):
            at = match.start() + 1
            continue
        value = match.end()
        if text.startswith(_FILTERED, value):
            continue
        if line_end < value:
            line_end = text.find("\n", value)
            if line_end < 0:
                line_end = len(text)
        end = min(_value_end(text, value, scans), line_end)
        if end > value:
            spans.append((value, end))
            pos = end
    return spans


def _wider_line_spans(line: str, argument: bool) -> list[tuple[int, int]]:
    """What :func:`_wider_filtered` filters on *line* besides the pairs:
    the value of a ``name: `` of :data:`_LOG_NAME_WIDE` that the scrub
    reads none of, a phrase (:func:`_log_phrase_is_secret`) or a run
    (:func:`_log_name_is_secret`) a quote follows, named like a secret: on
    a log line, of the first, to the line's end; in an *argument*, of each,
    as :func:`_colon_values_filtered` ends one; and the value of
    every secret-named ``name =`` (:data:`_SPACED_ASSIGN`), quoted to its
    closing quote on the line (:func:`_closing_quote_on_line`), or else to
    the next override (:func:`_next_override`), or the line's end.  In
    linear time: each value is read from past the one before."""
    spans: list[tuple[int, int]] = []
    pos = 0
    shell = argument and "\\" + _SHELL_QUOTE in line
    for match in _LOG_NAME_WIDE.finditer(line) if ":" in line else ():
        value = match.end()
        if match.start() < pos:
            continue
        run = _log_name_is_secret(match.group(1))
        if run and line[value - 1] != ":":
            continue  # a name: the scrub reads, filtered there
        if not run and not _log_phrase_is_secret(line, match.start(1)):
            continue
        if not argument:
            spans.append((value, len(line)))
            break
        start = match.start()
        quote = line[start - 1] if start > 0 and line[start - 1] in "'\"" else ""
        if quote:
            end = _colon_value_end(line, value, quote, len(line), shell)
        else:
            end = _next_override(line, value, len(line))
        spans.append((value, end))
        pos = end
    if "=" in line:
        pos = 0
        for match in _SPACED_ASSIGN.finditer(line):
            if match.start() < pos or not _key_named_like_a_secret(match.group(2)):
                continue
            value = match.end()
            quote = match.group(1)
            if quote:
                end = _closing_quote_on_line(line, quote, value)
                if end < 0:
                    end = len(line)
            else:
                end = _next_override(line, value, len(line))
            spans.append((value, end))
            pos = end
    return spans


def _wider_filtered(text: str, argument: bool = False) -> str:
    """*text*, scrubbed, with the values of the names read since #4073
    ``[Filtered]``: the pairs of :data:`_REPR_NAME_WIDE`
    (:func:`_wide_pair_spans`), and on each line the ``name: `` and
    ``name =`` of :func:`_wider_line_spans`.  It only puts a ``[Filtered]``
    in place of characters, each span on one line, and never of a URL
    (:func:`_urls`, whose credentials are redacted after): a span that
    would reach one ends where it starts, the blanks before it kept, and
    one that starts inside one is left out.  So it sends nothing the scrub
    did not, and reads what the scrub sends, not what it read.  Of an
    *argument* (:func:`_scrub_argument`), a ``name: `` value ends as there."""
    if "=" not in text and ":" not in text and "(" not in text:
        return text
    if not _may_name_a_secret(text):
        return text
    spans = _wide_pair_spans(text)
    start = 0
    for line in text.split("\n"):
        found = _wider_line_spans(line, argument)
        spans.extend((start + a, start + b) for a, b in found)
        start += len(line) + 1
    if not spans:
        return text
    urls = _urls(text) if "://" in text else []
    kept: list[tuple[int, int]] = []
    at = 0
    for first, last in _merged(spans):
        while at < len(urls) and urls[at][1] <= first:
            at += 1
        clear = _clear_of(first, last, urls, at)
        if clear < 0:
            continue
        if clear < last:
            while clear > first and text[clear - 1] in " \t":
                clear -= 1
        if clear > first and text[first:clear] != _FILTERED:
            kept.append((first, clear))
    return _render(text, kept) if kept else text
