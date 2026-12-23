r"""Where an HD map comes from, written as one string.

A scenario names its map with a single URI so the same value can be typed into a
form field, passed as a Hydra override (``map.source=...``), and stored in a
document.  The canonical form is::

    git+https://huggingface.co/datasets/OWNER/NAME@REF#PATH
    \______________ repository ____________/ \ref/ \path/

Only the repository is required; ``@ref`` defaults to the default branch and
``#path`` to the repository root.  ``#path`` is everything after the first
``#``, and ``@ref`` everything after the last ``@`` of the repository path --
the part after ``scheme://host/`` or an scp-like ``user@host:`` -- so a ref may
contain ``/`` (``@feature/x``) but not ``@``.  A local repository (a plain
path or a ``file://`` URL) may have ``@`` in a directory name: there the split
is chosen by what exists on disk (see :func:`_split_trailing_ref`).  A ref that
is a full commit hash *pins* the map -- the same URI names the same bytes forever, which is what makes a
scenario's result reproducible -- so :meth:`MapSource.pinned` is what the rest
of this package asks before taking any shortcut that could hand back a different
revision.  A full hash is kept in lower case, as git spells the commit.  An
abbreviated one is a ref like a branch: the cache expands it to the commit it
names (:meth:`~...maps.cache.GitMapCache.at_tip`).

:meth:`MapSource.parse` also accepts the ``/tree/<ref>/<path>`` URLs of both
hosts (and GitHub's ``/blob/``, HuggingFace's ``/resolve/``), and GitLab's
``/-/tree/``, ``/-/blob/`` and ``/-/raw/`` ones, subgroups included, and the
``/src/<ref>/<path>`` ones of Bitbucket (``bitbucket.org``) and
``/src/branch|tag|commit/<ref>/<path>`` ones of Gitea and Forgejo (any
other host, ``codeberg.org`` among them).  A commit's or a release's page
on a host it knows (GitHub, HuggingFace, Codeberg, Bitbucket, GitLab's
``/-/commit/``) names a ref and the root; their other pages that name no
revision (a history, a pull request) are refused.  Pasting the page
you are looking at is the intended way in, so the anchor such a page's URL may
end in (``#L10``, ``#readme``) is not taken for a path, and the query of an
``http(s)`` URL (``?tab=readme-ov-file``) is dropped.

A repository URL may carry credentials (``https://oauth2:TOKEN@host/...``).
:func:`redacted_url` is what every message, log line and file of this package
writes instead of the URL itself.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit, urlunsplit

__all__ = [
    "MapSource",
    "MapSourceError",
    "redacted_url",
    "url_cache_key",
    "url_without_credentials",
    "url_without_password",
]


class MapSourceError(ValueError):
    """A map source URI could not be understood."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


#: The ``/<kind>/<ref>/<path...>`` infix a web UI puts between the repository
#: and the file being viewed.  ``tree`` and ``blob`` are GitHub's, ``resolve``
#: and ``raw`` are HuggingFace's download and source views, ``src`` is
#: Bitbucket's and Gitea's (see :data:`_GITEA_REF_KINDS`).  GitLab's
#: ``/-/<kind>/`` form is handled separately (see :data:`_GITLAB_VIEW_KINDS`).
_WEB_VIEW_SEGMENTS = ("tree", "blob", "resolve", "raw", "src")

#: The segment Gitea and Forgejo put between ``src`` and the ref, saying
#: what kind of ref it is: ``/src/branch/main/maps/T``.  Bitbucket's
#: ``/src/<ref>/`` has none, so on ``bitbucket.org`` the segment after
#: ``src`` is always the ref; elsewhere one of these, followed by a ref, is
#: skipped.
_GITEA_REF_KINDS = ("branch", "tag", "commit")

#: The host whose ``/src/`` view names the ref directly.
_BITBUCKET_HOST = "bitbucket.org"

#: The segment GitLab puts between a repository and its web views, which is
#: what makes a subgroup path (``group/subgroup/repo``) unambiguous.
_GITLAB_VIEW_MARKER = "-"

#: The ``/-/<kind>/<ref>/<path...>`` views of GitLab that name a ref and path.
_GITLAB_VIEW_KINDS = ("tree", "blob", "raw")

#: The pages of one revision, by host: the segment after the repository and
#: what follows it.  ``commit`` is followed by one commit hash (``/-/commit/``
#: on GitLab, ``commits`` on Bitbucket); ``releases`` by ``tag/<tag>``
#: (``/-/tags/<tag>`` on GitLab).  Such a page names a ref and no path, so it
#: is read as ``REPO@REF``, the repository root (#4051).
_COMMIT_PAGES = {
    "github.com": "commit",
    "huggingface.co": "commit",
    "codeberg.org": "commit",
    _BITBUCKET_HOST: "commits",
}
_RELEASE_HOSTS = ("github.com", "codeberg.org")

#: Pages of those hosts (and GitLab's ``/-/`` ones) that name no single
#: revision -- a branch's history, a comparison, a pull request -- and so are
#: refused rather than handed to git as if they were a repository (#4051).
_NOT_A_REVISION_PAGES = {
    "github.com": (
        "commit",
        "commits",
        "compare",
        "pull",
        "pulls",
        "issues",
        "releases",
    ),
    "huggingface.co": ("commit", "commits", "discussions"),
    "codeberg.org": ("commit", "commits", "compare", "pulls", "issues", "releases"),
    _BITBUCKET_HOST: ("commits", "pull-requests"),
}
_GITLAB_NOT_A_REVISION_KINDS = (
    "commit",
    "commits",
    "tags",
    "compare",
    "merge_requests",
    "issues",
)

#: Repository path prefixes HuggingFace puts in front of an owner/name pair.
#: A model repository has no prefix at all, which is why this is a lookup
#: rather than a fixed number of segments to skip.
_HF_REPO_PREFIXES = ("datasets", "spaces")

_SCP_LIKE = re.compile(r"^[A-Za-z0-9_.+-]+@[A-Za-z0-9_.-]+:(?!/)")

#: The ``user@host:`` prefix of an scp-like URL, absolute path or not.
_SCP_HOST = re.compile(r"^[A-Za-z0-9_.+-]+@[A-Za-z0-9_.-]+:")

#: A full git object name.  Abbreviated hashes are deliberately not pins: they
#: are not guaranteed to stay unambiguous as a repository grows.
_FULL_COMMIT = re.compile(r"[0-9a-fA-F]{40}")

#: What could be an abbreviated commit hash: git takes no fewer than four
#: digits.  A branch or a tag can be spelled so as well, and is what such a
#: ref names when the remote has one.
_ABBREVIATED_COMMIT = re.compile(r"[0-9a-fA-F]{4,39}")

#: The fragment of a browser page's URL that is an anchor on the page rather
#: than a path in the repository, matched in lower case: a line or a range of
#: them (GitHub's ``#L10``, ``#L10-L20``, ``#L10C2-L12C5``) and a README's
#: (``#readme``, ``#readme-ov-file``, a heading's ``#user-content-...``).
_PAGE_ANCHOR = re.compile(
    r"^(l[0-9]+(c[0-9]+)?(-l[0-9]+(c[0-9]+)?)?|readme|readme-ov-file|user-content-.*)$"
)

#: What redacted credentials read as.
_REDACTED = "***"

#: The schemes whose user name alone can be a secret: a token can stand in
#: for it (``https://TOKEN@github.com/...``).  An ssh user name is not one.
_TOKEN_USER_SCHEMES = ("http", "https", "git+http", "git+https", "ftp", "ftps")

#: Schemes that end like one of :data:`_TOKEN_USER_SCHEMES` but whose user
#: name is not a secret either (``sftp`` is ssh's): :func:`_token_user`.
_NOT_TOKEN_USER_SCHEMES = ("sftp",)

#: Characters that end a URL's authority (``user@host:port``) in a text.
_AUTHORITY_END = "/?# \t\r\n'\"<>"

#: The first ``@`` after an authority, or what ends the URL in a text before
#: one: where the userinfo of a password holding a raw ``/`` ends (#4042).
_AT_OR_URL_END = re.compile(r"[@ \t\r\n'\"<>]")

#: What starts a port after a ``host:``, where a password would start after
#: a ``user:``: digits, or a template's ``$`` or ``{`` (``host:${PORT}``).
_PORT_START = re.compile(r"[0-9${]")

#: What a template (``${oc.env:VAR,host}``, ``{host}``) holds in a host.
_TEMPLATE = re.compile(r"[${]")

#: What ends an authority and starts its path, query or fragment.
_PATH_START = re.compile(r"[/?#]")


def _scheme_before(text: str, mark: int) -> str:
    """The scheme that ends at *mark* (the ``://`` at that index) in *text*."""
    start = mark
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] in "+.-"):
        start -= 1
    return text[start:mark]


def _token_user(scheme: str, redact: bool) -> bool:
    """Whether a user name with no password may be a token under *scheme*
    (:func:`_scheme_before`, read back over the letters before ``://``).

    Redacting, a scheme that only ends with a token scheme counts too: the
    letters read back may be glued to the real one -- the ``t`` of a ``\\t``
    a ``repr()`` or JSON writes (``'clone\\thttps://TOKEN@host'``), or a
    word (``bazhttps://``) -- and a token sent is worse than a user name
    hidden (#4038).  A cache key (*redact* false) reads the scheme as it is.
    """
    scheme = scheme.lower()
    if scheme in _TOKEN_USER_SCHEMES:
        return True
    return (
        redact
        and scheme.endswith(_TOKEN_USER_SCHEMES)
        and scheme not in _NOT_TOKEN_USER_SCHEMES
    )


def _rewrite_userinfo(
    text: str,
    redact: bool,
    drop_token_user: bool = False,
    drop_token_userinfo: bool = False,
) -> str:
    """*text* with the userinfo of every ``scheme://user:password@host`` in it
    rewritten.

    With *redact*, a password becomes ``***``, and so does a user name with
    no password where a token can stand in for one (:data:`_TOKEN_USER_SCHEMES`).
    Without, only the password goes, with its ``:``; with *drop_token_user*
    as well, such a user name goes too, with its ``@``; with
    *drop_token_userinfo*, the whole userinfo of such a scheme goes, a user
    name before a password too.
    """
    pieces: list[str] = []
    start = 0
    # The last search for an ``@`` after an authority: from where, what it
    # found, and the last ``://`` before that, if a path follows it: the
    # same from anywhere up to that (linear in many URLs).
    searched, found_at, glued = -1, -1, -1
    while True:
        mark = text.find("://", start)
        if mark == -1:
            break
        authority_start = mark + 3
        end = authority_start
        while end < len(text) and text[end] not in _AUTHORITY_END:
            end += 1
        if redact and text.startswith("://", end - 1):
            # Another URL's ``://`` ends this authority, with nothing
            # between the two (``https://h,https://TOKEN@g``): end it where
            # that URL's scheme starts, so the next round reads that URL's
            # userinfo too (#4040).  A cache key reads the text as it did.
            end -= 1 + len(_scheme_before(text, end - 1))
        authority = text[authority_start:end]
        at = authority.rfind("@")
        # What the authority holds before a glued URL's scheme
        # (``https://h,https://...``), which is not that URL's.
        head = authority
        if text.startswith("://", end - 1):
            head = authority[: -1 - len(_scheme_before(text, end - 1))]
        colon_at = -1 if head.startswith("[") else head.find(":")
        if (
            redact
            and at == -1
            and colon_at >= 0
            and not _PORT_START.match(text, authority_start + colon_at + 1)
            and not _TEMPLATE.search(head, 0, colon_at)
        ):
            # A ``user:`` that no port follows, cut short: a password holding
            # a raw ``/``, ``://``, ``?`` or ``#`` (``https://u:p/q@h``).  Its
            # userinfo goes on to the next ``@`` before the URL ends (#4042).
            # Not an IPv6 host's (``[::1]``), nor a template's
            # (``${oc.env:VAR,host}``, ``host:${PORT}``), nor up to the ``@``
            # in the path of a URL glued after a ``host:``
            # (``https://h:https://g/o@v``).
            if not searched <= end <= found_at:
                searched = end
                found = _AT_OR_URL_END.search(text, end)
                found_at = len(text) if found is None else found.start()
                glued = text.rfind("://", authority_start, found_at)
                if glued >= 0 and not _PATH_START.search(text, glued + 3, found_at):
                    glued = -1
            if text.startswith("@", found_at) and glued < authority_start:
                end = found_at + 1
                while end < len(text) and text[end] not in _AUTHORITY_END:
                    end += 1
                if text.startswith("://", end - 1):
                    # A URL glued after the host: the next round reads it.
                    end -= 1 + len(_scheme_before(text, end - 1))
                authority = text[authority_start:end]
                at = authority.rfind("@")
        pieces.append(text[start:authority_start])
        if at == -1:
            pieces.append(authority)
        else:
            userinfo = authority[:at]
            user, colon, _ = userinfo.partition(":")
            token_user = _token_user(_scheme_before(text, mark), redact)
            host = authority[at:]
            if not redact:
                rewritten = user
                if token_user and (
                    drop_token_userinfo or (drop_token_user and not colon)
                ):
                    rewritten = ""
                    host = authority[at + 1 :]
            elif colon:
                rewritten = f"{user}:{_REDACTED}"
            elif token_user:
                rewritten = _REDACTED
            else:
                rewritten = userinfo
            pieces.append(rewritten + host)
        start = end
    pieces.append(text[start:])
    return "".join(pieces)


def redacted_url(text: str) -> str:
    """*text* -- a URL, or a message holding some -- safe to show or write.

    The password of every ``scheme://user:password@host`` becomes ``***``, as
    does an http(s) user name with no password, which is how a token is
    often passed (``https://TOKEN@github.com/...``), also when letters are
    glued before the scheme (``\\thttps://`` in a ``repr()``, #4038).  An
    ssh user name (``ssh://git@host``, ``git@host:o/r``) is kept: it is not
    a secret.  A URL without credentials comes back unchanged.
    """
    return _rewrite_userinfo(text, True)


def url_without_password(url: str) -> str:
    """*url* without the password of its userinfo, the user name kept.

    What a cache entry is keyed on: the same repository reached with another
    token is the same entry, and a URL with no password -- every URL the
    cache was keyed on before -- is its own key, unchanged.
    """
    return _rewrite_userinfo(url, False)


def url_cache_key(url: str) -> str:
    """*url* as a cache entry is keyed on: without its credentials' secrets.

    :func:`url_without_password`, and an http(s) user name with no password
    dropped as well, since that is how a token is often passed
    (``https://TOKEN@github.com/...``): the same repository reached with
    another token is the same entry either way (#2541).  An ssh user name,
    and the user name before a password, are kept, so every other URL keys
    the entry it always did.
    """
    return _rewrite_userinfo(url, False, True)


def url_without_credentials(url: str) -> str:
    """*url* without what may be a credential in its userinfo: all of it
    under a scheme a token can stand in a user name for
    (:data:`_TOKEN_USER_SCHEMES`: ``https://oauth2:TOKEN@``,
    ``https://gitlab-ci-token:JOB@``, ``https://TOKEN@`` alike), and the
    password of any other (``ssh://git:pw@`` becomes ``ssh://git@``).

    What :func:`~autoware_carla_scenario.scenario_hash.scenario_hash` digests
    of a map source, so every token form of one repository hashes alike
    (#4050); an ssh user name, which names a real account, is kept.  A URL
    without userinfo comes back unchanged.  Not a cache key: that is
    :func:`url_cache_key`, which keeps a user name before a password.
    """
    return _rewrite_userinfo(url, False, True, True)


def looks_like_commit(ref: str) -> bool:
    """Whether *ref* is spelled like a commit hash, full or abbreviated."""
    return bool(_ABBREVIATED_COMMIT.fullmatch(ref)) or bool(_FULL_COMMIT.fullmatch(ref))


def _canonical_ref(ref: str) -> str:
    """*ref*, a full commit hash in lower case as git spells it."""
    return ref.lower() if _FULL_COMMIT.fullmatch(ref) else ref


#: Characters ``git check-ref-format`` refuses anywhere in a ref name.
_REF_FORBIDDEN_CHARACTERS = " ~^:?*[\\"


def _ref_problem(ref: str) -> str:
    """Why *ref* is not a ref this package hands to git, or ``""`` if it is.

    The rules are those of ``git check-ref-format --allow-onelevel``, checked
    here rather than by running git: a branch, a tag, ``refs/...``, ``HEAD``
    and a full or abbreviated commit hash all pass.  On top of them a ref may
    not begin with ``-``, which git would read as an option of the command
    the ref is handed to (#1848), nor contain ``@`` or ``#``, which git
    allows but :attr:`MapSource.uri` cannot write for a remote repository:
    read back, the ref is what follows the last ``@`` and the path what
    follows the first ``#``, so the URI named another repository or ref
    (#2930).  An empty *ref* -- the default branch -- is
    not checked here; :class:`MapSource` allows it.
    """
    if ref.startswith("-"):
        return "it begins with '-'"
    for character in ref:
        code = ord(character)
        if code < 0x20 or code == 0x7F:
            return "it contains a control character"
        if character in _REF_FORBIDDEN_CHARACTERS:
            return f"it contains {character!r}"
    if ref == "@":
        return "'@' alone is not a ref"
    if ".." in ref:
        return "it contains '..'"
    if "@{" in ref:
        return "it contains '@{'"
    for character in "@#":
        if character in ref:
            return (
                f"it contains {character!r}, which a map source URI cannot "
                "hold in a ref"
            )
    if ref.startswith("/") or ref.endswith("/") or "//" in ref:
        return "it has an empty '/'-separated component"
    if ref.endswith("."):
        return "it ends with '.'"
    for component in ref.split("/"):
        if component.startswith("."):
            return "a '/'-separated component begins with '.'"
        if component.endswith(".lock"):
            return "a '/'-separated component ends with '.lock'"
    return ""


def _repository_path_start(url: str) -> int:
    """Index in *url* where the repository path begins.

    Everything before it is the host part, whose ``@`` is userinfo and never a
    ref: past ``scheme://authority`` for a URL (the authority ends at the first
    ``/``), past ``user@host:`` for an scp-like URL, and the whole string for a
    plain path.
    """
    scheme_end = url.find("://")
    if scheme_end != -1:
        authority_start = scheme_end + 3
        slash = url.find("/", authority_start)
        return len(url) if slash == -1 else slash
    scp = _SCP_HOST.match(url)
    if scp is not None:
        return scp.end()
    return 0


def _local_directory(url: str) -> str:
    """The filesystem path *url* names, or ``""`` if it is not a local one.

    A plain absolute path is its own answer; a ``file://`` URL with an empty or
    ``localhost`` authority gives its path.  Percent escapes are left as they
    are: the answer only feeds :func:`os.path.isdir`, and an escaped ``%40`` is
    not an ``@`` to split on in the first place.
    """
    if url.startswith("/"):
        return url
    for prefix in ("file://localhost/", "file:///"):
        if url.startswith(prefix):
            return url[len(prefix) - 1 :]
    return ""


def _split_trailing_ref(url: str) -> tuple[str, str]:
    """Split ``...repo@ref`` into ``(repo, ref)``.

    The ref is the text after the *last* ``@`` of the repository path (see
    :func:`_repository_path_start`), so it may contain ``/`` (``feature/x``)
    while the userinfo in ``https://user@host/owner/repo`` and the user in an
    scp-like ``git@host:repo.git`` are left alone.  The last ``@`` is
    unambiguous for every ref git creates in practice; the price is that a ref
    cannot contain ``@`` and a remote repository path cannot either (write it
    as ``%40`` in a URL).

    A local repository -- a plain path or a ``file://`` URL -- may well have an
    ``@`` in a directory name (``/nix/store/...``, ``/home/user@corp``), and
    there the filesystem decides:

    1. if the whole of *url* is an existing directory, it has no ref;
    2. otherwise the ref follows the last ``@`` whose left-hand side is an
       existing directory;
    3. if no such ``@`` exists, the last ``@`` decides, as for a remote URL.
    """
    start = _repository_path_start(url)
    at = url.rfind("@", start)
    if at == -1:
        return url, ""
    local = _local_directory(url)
    if local:
        offset = len(url) - len(local)
        if os.path.isdir(local):
            return url, ""
        candidate = at
        while candidate >= start:
            if os.path.isdir(local[: candidate - offset]):
                return url[:candidate], url[candidate + 1 :]
            candidate = url.rfind("@", start, candidate)
    return url[:at], url[at + 1 :]


def _on_host(host: str, domain: str) -> bool:
    """Whether *host* (lower-case, as ``SplitResult.hostname`` gives it) is
    *domain* or one of its subdomains (``www.github.com``); a fully qualified
    host's one trailing dot (``github.com.``) is not part of the name."""
    if host.endswith("."):
        host = host[:-1]
    return host == domain or host.endswith("." + domain)


def _not_a_repository_page(url: str) -> MapSourceError:
    """The error for a page of *url*'s repository that names no map (#4051)."""
    return MapSourceError(
        f"{redacted_url(url)!r} is a web page of a repository, not a "
        "repository URL, and names no single revision of it. Paste the "
        "/tree/<ref>/<path> page of the map instead, or write REPO@REF#PATH."
    )


def _revision_page_ref(host: str, kind: str, rest: list[str]) -> str:
    """The ref a known host's page ``<repo>/<kind>/<rest...>`` names, or ``""``.

    ``""`` means the page is none of :data:`_COMMIT_PAGES`' or a release's,
    and raises nothing: whether to refuse it is the caller's.
    """
    for domain, commit_kind in _COMMIT_PAGES.items():
        if not _on_host(host, domain):
            continue
        if kind == commit_kind and len(rest) == 1:
            if domain == _BITBUCKET_HOST and rest[0] in ("branch", "tag"):
                return ""
            return unquote(rest[0])
        if (
            domain in _RELEASE_HOSTS
            and kind == "releases"
            and len(rest) >= 2
            and rest[0] == "tag"
        ):
            return "/".join([unquote(segment) for segment in rest[1:]])
    return ""


def _is_refused_page(host: str, kind: str) -> bool:
    """Whether ``<repo>/<kind>/...`` on *host* is a page git cannot clone."""
    for domain, kinds in _NOT_A_REVISION_PAGES.items():
        if _on_host(host, domain) and kind in kinds:
            return True
    return False


def _normalise_web_url(url: str) -> tuple[str, str, str]:
    """Return ``(repo_url, ref, path)`` for a browser URL, or the URL unchanged.

    A URL that carries no web-view segment is already a clone URL, so it comes
    back with an empty ref and path rather than being rejected: ``parse`` layers
    the explicit ``@ref#path`` on top of whatever this finds.

    An ``http(s)`` URL loses its query (GitHub's README tab,
    ``?tab=readme-ov-file``): it is the page's, git cannot clone a URL that
    has one, and a web view is rebuilt without it all the same (#3971).
    """
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return url, "", ""
    if parts.scheme in ("http", "https") and "?" in url:
        # Cut the string rather than rebuild it, so that the rest is kept
        # exactly as typed.  A '?' ends the authority, so the first one
        # starts the query.
        url = url.partition("?")[0]
        parts = urlsplit(url)

    segments = [segment for segment in parts.path.split("/") if segment]
    # The host alone, lower-cased: no userinfo, no port, any case (#2729).
    host = parts.hostname or ""

    # How many leading segments name the repository itself.  Two everywhere --
    # owner and name -- plus HuggingFace's optional repo-type prefix.
    repo_len = 2
    if (
        _on_host(host, "huggingface.co")
        and segments[:1]
        and (segments[0] in _HF_REPO_PREFIXES)
    ):
        repo_len = 3

    # GitLab: ``<group>[/<subgroup>...]/<repo>/-/<kind>/<ref>/<path...>``.  The
    # ``-`` marker ends the repository, however many groups precede it.  Only
    # where no GitHub/HuggingFace view follows the owner/name pair, and never
    # on those two hosts: there a ``-`` is a directory inside the viewed path.
    marker = -1
    gitlab_like = not (
        _on_host(host, "github.com")
        or _on_host(host, "huggingface.co")
        or (len(segments) > repo_len and segments[repo_len] in _WEB_VIEW_SEGMENTS)
    )
    if gitlab_like:
        for index in range(1, len(segments)):
            if segments[index] == _GITLAB_VIEW_MARKER:
                marker = index
                break
    if marker != -1:
        kind = segments[marker + 1] if marker + 1 < len(segments) else ""
        if kind in _GITLAB_NOT_A_REVISION_KINDS:
            # A commit's or a tag's page names a ref and no path (#4051).
            rest = segments[marker + 2 :]
            if (kind == "commit" and len(rest) == 1) or (kind == "tags" and rest):
                gitlab_url = urlunsplit(
                    (
                        parts.scheme,
                        parts.netloc,
                        "/" + "/".join(segments[:marker]),
                        "",
                        "",
                    )
                )
                return gitlab_url, "/".join([unquote(s) for s in rest]), ""
            raise _not_a_repository_page(url)
        if (
            marker + 2 >= len(segments)
            or segments[marker + 1] not in _GITLAB_VIEW_KINDS
        ):
            return url, "", ""
        gitlab_url = urlunsplit(
            (parts.scheme, parts.netloc, "/" + "/".join(segments[:marker]), "", "")
        )
        # Decoded as the GitHub/HuggingFace ref and path below are, segment
        # by segment after the split (#1052).
        gitlab_ref = unquote(segments[marker + 2])
        gitlab_path = "/".join([unquote(segment) for segment in segments[marker + 3 :]])
        return gitlab_url, gitlab_ref, gitlab_path

    if len(segments) > repo_len and segments[repo_len] not in _WEB_VIEW_SEGMENTS:
        # A commit's or a release's page on a host whose pages this knows
        # names a ref and no path; another page of one names no revision at
        # all.  On any other host the URL may be a clone URL (#4051).
        kind = segments[repo_len]
        page_ref = _revision_page_ref(host, kind, segments[repo_len + 1 :])
        if page_ref:
            repo_url = urlunsplit(
                (
                    parts.scheme,
                    parts.netloc,
                    "/" + "/".join(segments[:repo_len]),
                    "",
                    "",
                )
            )
            return repo_url, page_ref, ""
        if _is_refused_page(host, kind):
            raise _not_a_repository_page(url)

    if len(segments) <= repo_len or segments[repo_len] not in _WEB_VIEW_SEGMENTS:
        return url, "", ""

    repo_segments = segments[:repo_len]
    rest = segments[repo_len + 1 :]
    if (
        segments[repo_len] == "src"
        and len(rest) >= 2
        and rest[0] in _GITEA_REF_KINDS
        and not _on_host(host, _BITBUCKET_HOST)
    ):
        # Gitea/Forgejo: `src/<kind>/<ref>/<path...>`.
        rest = rest[1:]
    if not rest:
        return url, "", ""

    # A page URL percent-encodes its ref and path (a HuggingFace PR ref is
    # ``refs%2Fpr%2F3``, a space is ``%20``), so each segment is decoded --
    # after the split, so that an encoded '/' stays inside its own segment
    # and never moves the ref/path boundary (#1052).
    ref = unquote(rest[0])
    path = "/".join([unquote(segment) for segment in rest[1:]])
    repo_url = urlunsplit(
        (parts.scheme, parts.netloc, "/" + "/".join(repo_segments), "", "")
    )
    return repo_url, ref, path


def _is_page_anchor(url: str, fragment: str, web_ref: str) -> bool:
    """Whether *fragment* of the browser URL *url* is an anchor, not a path.

    Only an ``http(s)`` URL is a page.  On a web view of a ref
    (``/tree/<ref>/...``, *web_ref* found) the page's own path names the
    directory, so any fragment is the page's; on any other page, only one
    :data:`_PAGE_ANCHOR` matches -- ``https://example.com/maps.git#town``
    still names ``town``.
    """
    scheme = url.split("://", 1)[0].lower() if "://" in url else ""
    if scheme not in ("http", "https"):
        return False
    return bool(web_ref) or bool(_PAGE_ANCHOR.match(fragment.lower()))


def _is_repository(url: str) -> bool:
    """Whether *url* is something git could clone.

    Deliberately as wide as git itself: an ``https://`` URL, an scp-like
    ``git@host:owner/name``, a ``file://`` URL, and a plain absolute path are
    all repositories a map can be published in -- the last two being how a team
    shares one over a filesystem, and how these tests build one.
    """
    if _SCP_LIKE.match(url) or url.startswith("/"):
        return True
    parts = urlsplit(url)
    if not parts.scheme:
        return False
    return bool(parts.netloc) or (parts.scheme == "file" and bool(parts.path))


@dataclass(frozen=True)
class MapSource:
    """A git repository, a ref inside it, and the directory holding the map.

    Attributes:
        repo_url: The URL :mod:`~autoware_carla_scenario.maps.cache` clones.
        ref: Branch, tag or commit.  Empty means the default branch.  Any
            other value must be a name ``git check-ref-format`` accepts,
            must not begin with ``-`` and must not contain ``@`` or ``#``
            (see :func:`_ref_problem`).
        path: POSIX path of the map directory inside the repository.  Empty
            means the repository root.  It may not contain a control
            character (a newline, a tab), nor an empty, ``.`` or ``..``
            component.
    """

    repo_url: str
    ref: str = ""
    path: str = ""

    def __post_init__(self) -> None:
        if not self.repo_url:
            raise MapSourceError("A map source needs a repository URL.")
        # Both reach a git command line (maps/cache.py), where a leading '-'
        # would be read as an option.  The cache ends git's options before
        # them as well; refusing them here is what makes a bad source fail
        # where it was written rather than in the middle of a fetch (#1848).
        if self.repo_url.startswith("-"):
            raise MapSourceError(
                f"{redacted_url(self.repo_url)!r} is not a repository URL: it "
                "begins with '-'."
            )
        if self.ref:
            problem = _ref_problem(self.ref)
            if problem:
                raise MapSourceError(
                    f"{self.ref!r} is not a usable git ref: {problem}."
                )
        # The path becomes a line of `git sparse-checkout set --stdin`
        # (maps/cache.py), where a newline would add a pattern of its own
        # (`/*`, the whole repository), and a file name nowhere (#2233).
        for character in self.path:
            code = ord(character)
            if code < 0x20 or code == 0x7F:
                raise MapSourceError(
                    f"{self.path!r} is not a usable map path: it contains a "
                    "control character."
                )
        # The path is joined onto the checkout, the map root and the derived
        # directory, and it is a sparse-checkout pattern (`/<path>/`), which
        # git matches literally: `./maps/T` or `maps//T` checks nothing out
        # on a fresh cache, yet resolves once `maps/T` is checked out, and is
        # recorded as an entry of its own.  A `..` reaches out of all three
        # directories.  So a path is spelled one way, without them (#2269).
        if self.path:
            for part in self.path.split("/"):
                if part in ("", ".", ".."):
                    what = "an empty" if not part else f"a {part!r}"
                    raise MapSourceError(
                        f"{self.path!r} is not a usable map path: it has "
                        f"{what} component; write the directory as "
                        "DIR/SUBDIR, relative to the repository root."
                    )

    # -- parsing --------------------------------------------------------

    @classmethod
    def parse(cls, uri: str) -> "MapSource":
        """Return the source *uri* names.

        Raises:
            MapSourceError: If *uri* is empty, is not a URL at all (an
                unclosed ``[``), names no repository, its ref is not one git
                accepts (see :func:`_ref_problem`), or its path has a control
                character or an empty, ``.`` or ``..`` component.
        """
        text = (uri or "").strip()
        if not text:
            raise MapSourceError("A map source needs a repository URL.")
        try:
            return cls._parse_text(uri, text)
        except MapSourceError:
            raise
        except ValueError as exc:
            # urlsplit's own complaint (an unclosed IPv6 '['), which this
            # method's callers -- catching MapSourceError, as documented --
            # would otherwise let escape as a bare ValueError (#2279).
            raise MapSourceError(
                f"{redacted_url(uri)!r} is not a URL a repository can be "
                f"cloned from: {exc}"
            ) from exc

    @classmethod
    def _parse_text(cls, uri: str, text: str) -> "MapSource":
        """:meth:`parse` past its empty check; *text* is *uri* stripped."""
        written_as_source = text.startswith("git+")
        if written_as_source:
            text = text[len("git+") :]

        path = ""
        if "#" in text:
            text, _, path = text.partition("#")

        # The explicit ref wins over one read out of a browser URL: a person who
        # wrote `@main` meant `@main`, whatever page the rest was copied from.
        written = text
        text, ref = _split_trailing_ref(text)
        if not ref and len(text) < len(written):
            # `repo@` with nothing after it: a ref was meant, and none given.
            raise MapSourceError(
                f"{redacted_url(uri)!r} has an '@' but names no ref after it."
            )
        repo_url, web_ref, web_path = _normalise_web_url(text)
        if ref and web_ref and not web_path and not text.endswith("/"):
            # The '@' is inside the page's own ref segment
            # (`/tree/a@b/maps/T`): a browser leaves an '@' in a branch name
            # unencoded, and read as `@ref` it named the ref `b/maps/T` at
            # the repository root (#2932).  `/tree/main@v1` is as ambiguous.
            raise MapSourceError(
                f"{redacted_url(uri)!r} has an '@' inside the ref it names "
                f"({web_ref!r}, then {ref!r}): a map source cannot name a "
                "branch with an '@', and an '@ref' there is ambiguous. To pin "
                "another ref, write it after a '/' (/tree/<ref>/<path>@<ref>, "
                "or /tree/<ref>/@<ref> for the root) or on the repository URL "
                "(REPO@REF#PATH)."
            )
        if path and not written_as_source and _is_page_anchor(text, path, web_ref):
            path = ""
        ref = ref or web_ref
        path = path.strip("/") or web_path

        if not _is_repository(repo_url):
            raise MapSourceError(
                f"{redacted_url(uri)!r} is not a repository URL. Expected "
                "something like https://huggingface.co/datasets/OWNER/NAME@REF#PATH"
            )

        return cls(
            repo_url=repo_url.rstrip("/"),
            ref=_canonical_ref(ref),
            path=path.strip("/"),
        )

    # -- rendering ------------------------------------------------------

    @property
    def uri(self) -> str:
        """The canonical ``git+<repo>@<ref>#<path>`` form."""
        text = f"git+{self.repo_url}"
        if self.ref:
            text += f"@{self.ref}"
        if self.path:
            text += f"#{self.path}"
        return text

    @property
    def redacted_uri(self) -> str:
        """:attr:`uri` with its credentials redacted (:func:`redacted_url`).

        What a message or a log line names the source by.
        """
        return redacted_url(self.uri)

    @property
    def pinned(self) -> bool:
        """Whether this source names one immutable revision.

        True only for a full commit hash.  A branch or a tag can be moved, and a
        tag can be deleted and recreated, so neither fixes what a scenario runs
        against.
        """
        return bool(_FULL_COMMIT.fullmatch(self.ref))

    @property
    def names_commit(self) -> bool:
        """Whether the ref is spelled like a commit hash, full or abbreviated.

        An abbreviated hash is not :attr:`pinned` -- the cache still has to
        find the commit it abbreviates -- but it names one revision all the
        same, so nothing that ignores the ref may answer for it.
        """
        return looks_like_commit(self.ref)

    def at(self, ref: str) -> "MapSource":
        """Return this source pinned to *ref*."""
        return MapSource(
            repo_url=self.repo_url, ref=_canonical_ref(ref), path=self.path
        )

    @property
    def repo_name(self) -> str:
        """The repository's own name, without any host, owner or ``.git``
        suffix."""
        # An scp-like URL's `user@host:` is no part of the name, even with no
        # '/' after it (`git@example.com:maps.git`, #2269).
        path = _SCP_HOST.sub("", self.repo_url, count=1)
        tail = path.rstrip("/").rsplit("/", 1)[-1]
        return tail[:-4] if tail.endswith(".git") else tail

    @property
    def name(self) -> str:
        """What to call this map: its directory, falling back to the repo."""
        return self.path.rsplit("/", 1)[-1] if self.path else self.repo_name

    def with_path(self, path: str) -> "MapSource":
        """Return this source pointed at a different directory in the repo."""
        return MapSource(repo_url=self.repo_url, ref=self.ref, path=path.strip("/"))

    @property
    def directory(self) -> str:
        """The repository-relative directory holding the map.

        A source may point at the ``.osm`` itself -- that is what copying a file
        URL out of a repository browser gives you -- and the directory is what
        has to be checked out either way, so that ``map_projector_info.yaml``
        comes with it.  The resolver and the catalogue both need this answer,
        and it is one answer.
        """
        if not self.path.endswith(".osm"):
            return self.path
        head, separator, _ = self.path.rpartition("/")
        return head if separator else ""

    def __str__(self) -> str:
        return self.uri

    def __repr__(self) -> str:
        # The dataclass's own repr, with the repository URL redacted: a repr
        # lands in tracebacks, log lines and test reports.  A dataclass keeps
        # a __repr__ the class defines.
        return (
            f"MapSource(repo_url={redacted_url(self.repo_url)!r}, "
            f"ref={self.ref!r}, path={self.path!r})"
        )
