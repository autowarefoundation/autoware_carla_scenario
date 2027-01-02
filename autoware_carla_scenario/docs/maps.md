# HD Maps from a Git Repository

An HD map is not a file that belongs next to a scenario. It is published, it is
versioned, and several scenarios share it. So a scenario names its map with a
**source URI** pointing at a git repository, and the framework fetches it,
caches it, and reads it from there:

```yaml
map:
  name: Town10HD_Opt
  source: git+https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps@dea2cfeab0e00238c3bdbefc48621cefb3dc04a2#autoware_maps/Town10HD_Opt
```

A CARLA map that comes as a content pack, with its HD map inside, is named by
the pack instead (`map.pack`): see [CARLA Maps from Content Packs](content_packs.md).

Everything below is available two ways, because a scenario is written two ways:
in the [Scenario Editor](scenario_editor.md), and in the library that runs one.

## The URI

```
git+https://huggingface.co/datasets/OWNER/NAME@REF#PATH
\________________ repository ______________/ \_ref_/ \_path_/
```

Only the repository is required. `@REF` selects a branch, tag or commit and
defaults to the repository's own default branch; `#PATH` selects the directory
holding the map and defaults to the repository root.

A map is named after its directory (`#autoware_maps/Town10HD_Opt` is
`Town10HD_Opt`), and a map at the repository root after the repository
(`git+https://host/org/town01-map@main` is `town01-map`). The editor's map
library, the run and the OpenDRIVE cache all use that name; `map.name`
overrides it.

How the string is split:

1. A leading `git+` is dropped.
2. `#PATH` is everything after the first `#`.
3. `@REF` is everything after the **last `@` of the repository path**. The
   repository path starts after the host part — after `scheme://host/` for a
   URL, after `user@host:` for an scp-like URL — so an `@` in the host part is
   the user name, never a ref. A ref may therefore contain `/`:

| URI | Repository | Ref | Path |
| --- | --- | --- | --- |
| `git+https://github.com/o/r@feature/x#maps` | `https://github.com/o/r` | `feature/x` | `maps` |
| `https://user@example.com/o/r@v1` | `https://user@example.com/o/r` | `v1` | |
| `git@github.com:o/r.git@release/1.0#maps/T` | `git@github.com:o/r.git` | `release/1.0` | `maps/T` |
| `git@example.com:maps.git@v1` | `git@example.com:maps.git` | `v1` | |
| `file:///srv/maps@main#T` | `file:///srv/maps` | `main` | `T` |

Because the last `@` decides, a ref may not contain an `@`, and neither may
the path of a remote repository (write one as `%40`:
`https://example.com/o/a%40b@v1`).

A ref must be a name `git check-ref-format` accepts (a branch, a tag,
`refs/...`, `HEAD`, or a full or abbreviated commit hash), and it may not begin
with `-`, which git would read as an option. It may not contain `@` or `#`
either, though git allows both: a remote source's URI could not hold them, and
a page URL whose branch has one, encoded (`/tree/a%40b/...`, #2930) or not
(`/tree/a@b/...`, which would read as `@b/...`, #2932), is refused rather than
recorded as another repository or ref. So is an `@ref` written straight after
a page URL's own ref (`/tree/main@v1`): put it after a `/`
(`/tree/main/@v1`, `/tree/main/maps/T@v1`) or on the repository URL. So no space, control character,
`~`, `^`, `:`, `?`, `*`, `[`, `\`, `..` or `@{`; no empty, leading or
trailing `/`; no trailing `.`; and no `/`-separated part that begins with `.`
or ends in `.lock`. A repository may not begin with `-` either, and an `@`
must be followed by a ref. A path may not contain a control character, nor an
empty, `.` or `..` component (`#./maps/T`, `#maps//T`, `#maps/../T`): write
the directory as `maps/T`, relative to the repository root (a leading or
trailing `/` is dropped). Such a source is refused when it is parsed, before
any git command runs.

A local repository — a plain absolute path or a `file://` URL — may have an
`@` in a directory name (a Nix store path, a `user@domain` home directory), so
there the filesystem decides:

1. a path that is an existing directory as a whole has no ref:
   `/srv/maps@2/repo` is the repository `/srv/maps@2/repo`;
2. otherwise the ref follows the last `@` whose left-hand side is an existing
   directory: `/srv/maps@2/repo@feature/x` is the repository
   `/srv/maps@2/repo` at `feature/x`;
3. if no such `@` exists on this machine, the last `@` decides, as above.

To take the filesystem out of it, write the `@` of a directory name as `%40`
in a `file://` URL (`file:///srv/maps%402/repo@main`); git decodes it.

A full commit hash is stored in lower case, as git spells it, so
`@DEA2CFEA...` and `@dea2cfea...` are one pin and one cache entry.

An **abbreviated commit hash** (4 to 39 hex digits, `@dea2cfe`) works too: when
the remote has no branch or tag of that name, the commits of its branches and
tags are fetched (commits only, where the server can filter) and the one the
abbreviation names is used, exactly as a branch is resolved to its commit. The
answer is remembered beside the cache entry and, since the commit an
abbreviation names never moves, used from then on without asking the remote
again: a sweep over it looks the commits up once, and it resolves offline.
Once expanded, an abbreviation **stays pinned to that commit** on this machine,
even if the repository later gains another commit it abbreviates: only a
machine that has not expanded it yet reports it as ambiguous.
An abbreviation is matched in any case, but kept as written in the source: a
branch may be spelled with hex digits, and `CAFE` and `cafe` are two
branches. An abbreviation that matches no commit, or several, is an error
saying so; a commit reachable only from another ref (a pull request's) needs
its full hash. An abbreviation is not a pin -- it can grow ambiguous as the
repository does -- so **Pin to commit** rewrites it to the full hash; like a
pin, it never resolves to an unpacked directory (see below). Neither does a
branch or tag whose name is 4 or more hex digits (`@cafe`, `@2024`): it is
spelled like an abbreviation, and the shortcut cannot tell it from one.

A repository URL may carry credentials (`https://oauth2:TOKEN@host/o/r`).
They are passed to git as written, but every log line, error message,
`meta.json` / `.tip.json` and [crash report](crash_reports.md#credentials)
this framework writes shows them redacted
(`https://oauth2:***@host/o/r`; an http(s) user name with no password, which
is how a token is often passed, as `***`). The cache entry is keyed on the URL
without its password, or without that http(s) user name, so a replaced token
reuses the entry, and **Refresh** fetches with the token now in the source.
A map cached through a `https://TOKEN@host/...` URL before that user name was
dropped from the key is cloned again once, into the new entry.

The URL you actually have is the one in your browser's address bar, and that is
accepted as-is and normalised — GitHub's `/tree/<ref>/<path>` and HuggingFace's
`/tree/`, `/resolve/` and `/raw/` forms all parse, as do Gitea's and
Forgejo's `/src/branch/<ref>/<path>` (or `tag`, `commit`) and Bitbucket's
`/src/<ref>/<path>`. A commit's page (`/commit/<sha>`, GitLab's
`/-/commit/<sha>`, Bitbucket's `/commits/<sha>`) or a release's
(`/releases/tag/<tag>`, GitLab's `/-/tags/<tag>`) names that ref at the
repository root; a page that names no single revision -- a branch's history
(`/commits/<branch>`), a comparison, a pull request -- is refused, and
`/tree/<ref>/<path>` or `REPO@REF#PATH` says what it meant. Paste the page you are
looking at. The anchor such a URL may end in is the page's, not a path: on a
`/tree/`, `/blob/` (or other view) URL the view's own path wins over any `#`,
and on any other `https://` page a line anchor (`#L10`, `#L10-L20`) or a
README's (`#readme`, `#readme-ov-file`, `#user-content-...`) is dropped. A
source written with `git+` takes its `#PATH` as written. The query of an
`http(s)` URL is the page's too (GitHub's README tab,
`https://github.com/OWNER/NAME?tab=readme-ov-file`), and is dropped: git
cannot clone a URL with one.

Any git server works: HuggingFace, GitHub, GitLab, an internal host, a
`file://` path on a shared filesystem.

## What a map directory holds

A map is any directory containing a Lanelet2 `.osm`. This is the layout
Autoware publishes, and the one the editor's Map library looks for:

```console
autoware_maps/Town10HD_Opt
├── lanelet2_map.osm          # the map
├── map_projector_info.yaml   # the projection it is read with
└── pointcloud_map.pcd        # downloaded only for a sight distance or actor occlusion
```

Only the files this framework reads are pulled out of git-lfs — the `.osm`, the
`.xodr` if there is one, and the YAML beside them. A directory may hold
several `.osm` if one is `lanelet2_map.osm`, and several `.xodr` if one is
named after the directory (`Town10HD_Opt/Town10HD_Opt.xodr`; at the
repository root, after the repository): that is the one
`map.overwrite_xodr` installs into CARLA. Otherwise the map is ambiguous and
refused, naming the files, rather than read from whichever sorts first. The point cloud stays a
pointer file of a few hundred bytes, which is what keeps fetching a 2 MB map
from costing 22 MB. The exception is a content pack's Autoware map, whose
point cloud a sight distance or `driver.actor_occlusion` reads
([logical_scenarios.md](logical_scenarios.md#sight-distances)): then, and only
then, the pack's own files and the point cloud are fetched too. `git lfs pull` runs only while one of those files is still
a pointer -- not for a repository without LFS, and not on **Refresh** or **Pin
to commit** when nothing changed -- so git-lfs is needed only for a map that
keeps its files in LFS, and then a missing one is reported as such. A `.osm`,
the `.xodr` the map uses or `map_projector_info.yaml` that is still a git-lfs
pointer -- a pull that failed, a directory copied without `git lfs pull` -- is
refused, saying to run `git lfs pull`, rather than read as a broken map, an
OpenDRIVE to install into CARLA, or a descriptor that silently changes the
projection and origin.

A repository can carry symlinks, so each file is checked for where it really
is. The `.osm`, the `.xodr` and `map_projector_info.yaml` are used only when
they resolve to a regular file inside the map directory: a link within the
directory is followed, but one that leads out of it, dangles, or names a
directory is ignored, as if the file were absent. For
`map_projector_info.yaml` that holds for everything that reads it -- the
resolver, the projection and origin a run and a sweep read the map with, the
trajectory log's header, and the copies a T4 dataset and a driver's map set
carry -- and since the map is then read with the default projection and
the OpenDRIVE geoReference's origin (or (0, 0) without one), every coordinate
moves: an ignored descriptor is logged as a warning naming the file. A descriptor shared by several map variants
(`../common/map_projector_info.yaml`) has to be copied into each map
directory, and a git-annex checkout, whose files are links into
`.git/annex/objects`, is refused the same way for its `.osm` as well: unlock
the files (`git annex unlock`) or copy the map out. An
OpenDRIVE read back from CARLA is held to the same rule inside its derived
directory. A `#path` that is itself a link out of the checkout, or that
contains `..`, is refused. Local directories (`map.directory`) go through the
same file checks.

### How a map is read

`map_projector_info.yaml` names the projection the map's lat/lon is read
with, and every loader in this framework -- the run's `MapManager`, the
sweeper, the editor's preview, the ODD route check -- reads it the same way,
and the way Autoware does:

| `projector_type` | Read with |
| --- | --- |
| `MGRS` | `mgrs` (`MGRSProjector`) |
| `LocalCartesianUTM` | `utm` (`UtmProjector` at `map_origin`) |
| `LocalCartesian` | `local_cartesian` (`LocalCartesianProjector` at `map_origin`) |
| `TransverseMercator` | `transverse_mercator` (`TransverseMercatorProjector` at `map_origin`) |
| `Local` | `local_xy` (each node's local tags; see below) |

`LocalCartesianUTM` is read through UTM, not a local tangent plane, despite
its name: the two place a city-sized map tens of metres apart.

The projector is anchored at the whole `map_origin` -- latitude, longitude
and `altitude` -- as Autoware's `get_lanelet2_projector()` anchors it. Only
`LocalCartesian` uses the altitude: it measures every z from it, so near an
origin at 40 m a node's z, and the map-frame poses sent to Autoware, are its
`ele` less 40 m. The other projections ignore it. Each coordinate has to be
a finite number, the latitude within [-90, 90] and the longitude within
[-180, 180]; a quoted number (`latitude: "35.6"`) is read as that number,
and a missing or null `altitude` is 0. A `map_origin` that breaks
this -- `latitude: true`, `.nan`, a longitude of 200, a missing latitude --
is refused with an error naming the file and the field, rather than replaced
by the OpenDRIVE `geoReference`: every point on the map moves with it.

The projector's origin is not what places the Lanelet2 map against CARLA,
though: the OpenDRIVE frame starts at the `.xodr`'s `geoReference`, so that
is the point forwarded through the projector to find the offset between the
two maps (`MapManager.mgrs_offset`). Where `map_origin` and the
`geoReference` are the same point -- or the descriptor states no origin --
that changes nothing. Where they differ, the offset follows the
`geoReference`. Under `LocalCartesianUTM` and `MGRS` that is exact: UTM at
any origin is the same grid, translated, and MGRS ignores the origin. Under
`LocalCartesian` and `TransverseMercator` the map is read in a plane tangent
at `map_origin`, turned against the one tangent at the `geoReference`, and a
translation cannot take that rotation up: where the two origins part by more
than 0.5 m once projected, the run logs a warning naming both and the
distance, and the two files should be given the same origin.
A `Local` map is read from its local tags, which no projector placed, and its
frame is taken as the OpenDRIVE's.

A `projector_type: Local` map stores its map frame in each node's `local_x` and
`local_y` tags (and `local_z`, when it has one), which is what Autoware's own
loader reads. So does this framework: such a map is read with the `local_xy`
projection, which takes each node from its local tags and falls back to its
lat/lon (through UTM at the map origin) for a node without them. Set
`map.projector_type: utm` to read every node from its lat/lon instead.

The two agree only where the lat/lon were themselves derived from the local
tags with UTM, as on the official CARLA towns. A map converted by another tool
can differ by about 0.1 % -- 9 cm over 89 m, growing with distance from the
origin -- so the log says which reading was used, and a disagreement beyond
1 cm is logged as a warning.

### Maps are read once per process

Expanding a `--multirun` over many documents reads each map once and shares
it, with its routing graph, between the documents that name it: the log's
`Loaded Lanelet2 map from ...` line is written when a file is really read.
`scenario-expand`, `scenario-odd route` and the ssv2 converter share maps the
same way, and so do the runs: a Hydra multirun starts a queue a case, and
each queue's `MapManager` reads the shared Lanelet2 map -- with its routing
graph and route features, the stop lines and lanes a route search reads --
and the OpenDRIVE road network, its roads sampled once, rather than reading
and building them again for each case. An edited map, descriptor or OpenDRIVE
file, another `map.projector_type` and another version of a content pack are
each read anew.

At most two maps are kept, and the least recently used is let go first.
`AUTOWARE_CARLA_SCENARIO_LOADED_MAPS` changes that number: raise it when a
batch goes back and forth between more maps and there is memory for them (a
city map with its routing graph takes about a gigabyte), lower it to `1` to
hold one map at a time, or set `0` to keep none. It bounds the OpenDRIVE road
networks kept the same way.

In Python, `load_lanelet2_map` reads a map of the caller's own unless it is
given `cached=True`; a shared map must not be changed.

## Where maps are cached

`~/autoware_data/maps`, overridable with `AUTOWARE_DATA_DIR` (whose `maps`
subdirectory is used) or `AUTOWARE_CARLA_SCENARIO_MAP_CACHE` (used as-is).

That default is the same directory Autoware's own `demo_artifacts` ansible role
downloads map datasets into, unpacked at their repository-relative paths. So on
a machine that has run the Autoware setup, the map is **already there**:

```console
~/autoware_data/maps/autoware_maps/Town10HD_Opt/lanelet2_map.osm
```

and a source naming that path resolves to it in about a millisecond, cloning
nothing -- unless the source pins a commit, which an unpacked directory cannot
vouch for (see [Pinning, and why it matters](#pinning-and-why-it-matters)). A
map this framework did fetch itself lands under `.repos/` in the same root, so
the two never collide and the copy Autoware provisioned always wins.

An unpacked directory records no origin, and another repository can keep a map
at the same path, so the shortcut is taken only for a source naming a
repository that was unpacked there: the dataset Autoware's setup downloads
(`https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps`, however
it is spelled -- with or without `.git`, a user name or a trailing `/`). A root
that holds another dataset says so in a `.provisioned_from` file, one
repository URL per line (blank lines and `#` comments ignored), which then
replaces that default:

```console
$ cat ~/autoware_data/maps/.provisioned_from
# Unpacked here by our own setup
https://huggingface.co/datasets/OUR_ORG/our-maps
```

An empty `.provisioned_from` (or one holding only comments) lists no
repository, which turns the shortcut off for that root. A source naming any
other repository is cloned under `.repos/`, whatever is unpacked at its path;
the log says so once per directory, at INFO, naming the file to list the
repository in. An unpacked `.osm` that is still a git-lfs pointer (copied
without `git lfs pull`) is refused, saying to run `git lfs pull`, rather than
handed to Lanelet2 as a broken map.

Nothing re-reads a map's *contents* over the network once it is cached;
`refresh` is the only way to make it fetch again.

Whenever a directory is checked out -- the first time it is resolved, and on
every `refresh` -- its files that differ from the commit are checked out again
from it, offline: a file a checkout left half written (a full disk, Ctrl-C, a
SLURM or OOM kill) is not served, nor recorded as checked out, and a cached
file someone edited or deleted is put back. Only the directory resolved is
looked at, never another map's in the same entry, and a clean checkout costs
one `git diff`. Content pulled out of git-lfs reads as unchanged, so it is not
put back to a pointer or pulled again; a pull that was cut short is pulled
again. A warm resolve of a directory already checked out runs no checkout at
all, so a file damaged after that is repaired by **Refresh**.

One entry under `.repos/` holds one repository at one commit, and every map
in that repository shares it. Its sparse checkout only grows: resolving
`#autoware_maps/TownB` after `#autoware_maps/TownA` adds TownB beside TownA
rather than replacing it, so a map resolved earlier -- held by the editor, a
running case or a sweep over both -- keeps its files. The repository root (a
source with no `#path`) checks the whole tree out, but pulls out of git-lfs only
the map files at the root itself, not those of the maps in its subdirectories.
The entry's `meta.json` lists every directory checked out in it under
`materialised`.

That holds across processes too -- a sweep or a SLURM array resolving several
towns of one dataset at once, the editor beside a run. Every clone, fetch and
checkout of an entry is made holding its lock file (`<entry>.lock` beside it
under `.repos/`, taken with `flock`), so a second process waits for the first
and then adds its own directory. Each directory is checked out by a pattern
anchored at the repository root (`/Town10HD_Opt`), so `#Town10HD_Opt` does
not also bring a directory of the same name deeper in the tree. The lock file is close-on-exec, and a process
forked while it is held lets go of its copy at once, so a child never keeps an
entry locked.

The lock is only as good as the filesystem's `flock`:

- Where it cannot be taken at all (no `fcntl`, a read-only root, a filesystem
  that refuses `flock`), a warning says so once and the entry is changed
  without it. That is **best effort**: git's own lock files are retried, but
  two processes can still race and one lose its directory.
- On NFS mounted with `nolock`, `flock` succeeds but is local to each node:
  processes on one host exclude each other, processes on different hosts do
  not, and nothing warns. A SLURM array whose tasks run on several nodes over
  one shared cache root should either give each node a cache root of its own
  on local disk (`AUTOWARE_CARLA_SCENARIO_MAP_CACHE`), or resolve its maps
  once, serially, before the array starts (a `resolve_map` per map in the
  submitting job), so the tasks find them checked out and change nothing.

The cache needs **git 2.27 or later** (`git sparse-checkout add`, and a
sparse checkout that may hold nothing yet), so Ubuntu 22.04's 2.34 is enough:
it writes an entry's sparse-checkout file and settings itself rather than use
`sparse-checkout set --no-cone`, which only git 2.35 takes.

One question is asked, though, and it is asked before anything is fetched: when
the ref is a branch, a single `git ls-remote` resolves it to the commit it
points at right now, and everything after that runs as if the source had been
pinned to that commit. So a branch tracks, which is what it reads like -- and,
just as importantly, the cache entry is named after a commit, so a map that
moves lands at a *new path* rather than replacing the bytes under an old one.
Anything holding a parsed map keyed on its path therefore notices.

A machine that cannot reach the remote falls back to the commit that ref last
resolved to, so an offline run still works exactly as it did before. That
commit is noted per map directory (`<entry>.<hash of the path>.tip.json`
beside the entries under `.repos/`) and only once a resolve has that map
checked out at it -- not when `ls-remote` answers. A clone cut off after the
remote answered, a branch that moved while it was only browsed in the Map
library, or another map of the same branch resolved after it moved therefore
leaves the note naming the commit whose map is on disk, and the editor's
"downloaded" state follows the same note. Browsing keeps a note of its own
(`<entry>.listed.json`), which only an offline listing reads. An abbreviated
commit hash is noted per ref (`<entry>.tip.json`) as soon as it is expanded:
the commit it names never moves. A cache written by an older version, whose
per-ref note may name a commit that was never checked out, is read through
that note only where its commit's entry has the map checked out; otherwise
the map resolves again on the next online resolve, which writes the new note.

## Pinning, and why it matters

A source naming a branch means "whatever is on that branch today" -- and, since
the branch is re-resolved on every fetch, it means it literally. Two runs of the
same scenario a month apart are then two runs against two different maps, and
the result of one says nothing about the other.

A source naming a **full commit hash** is pinned: the same URI names the same
bytes forever.

```python
from autoware_carla_scenario.maps import pin_source

pin_source("https://huggingface.co/datasets/OWNER/NAME/tree/main/maps/T")
# 'git+https://huggingface.co/datasets/OWNER/NAME@<40-hex commit>#maps/T'
```

In the editor this is the **Pin to commit** button in the Scenario inspector,
which also tells you when a source is still unpinned.

A branch is resolved again by **every process** that resolves the source: each
task of a [SLURM batch](slurm.md) and each job of a multirun runs its own
`git ls-remote`, so a batch that runs while the branch moves mixes runs on two
commits. Each run's [trajectory log](trajectory_log.md) names the commit its
branch resolved to beside the configured ref (`"source":
"git+https://...@main#T (commit <40-hex>)"`), as it names a content pack with
the version it resolved to -- unless the run used the map as unpacked under
the map root, which no commit resolved. **Pin a commit to keep a batch on one
map.**

One consequence is worth stating plainly: an already-unpacked map directory
records no revision, so a **pinned source never uses one**. It always resolves
through git, where the commit is checked rather than assumed. Pinning would be
worthless otherwise.

## OpenDRIVE comes from CARLA

An Autoware map published for a CARLA town ships no `.xodr`, and should not: the
roads belong to the CARLA asset. So the OpenDRIVE is read back out of CARLA,
in the order that costs least:

1. one the repository ships, or one already cached;
2. the asset inside a local CARLA installation, named by the same
   `<MAP_NAME>_PATH` environment variable the rest of the framework uses
   (`TOWN10_HD_OPT_PATH`, and see `.env.example`) -- its original, see below;
3. a running server, over the CARLA Python API.

`ensure_xodr(..., refresh=True)` skips only the cached copy: it takes the
OpenDRIVE from CARLA again, but a `.xodr` the repository ships is still
returned, as it describes the map's own roads (#3839).

A run with `map.overwrite_xodr=true` installs its map's OpenDRIVE over that
asset, and the installed file **stays overwritten** after the run: a later run
naming the same CARLA map without `overwrite_xodr` loads those roads, not
CARLA's own. Before the first overwrite the installation's file is kept beside
it as `<file>.orig` (`Town10HD_Opt.xodr.orig`), once -- an existing `.orig` is
never replaced -- and an OpenDRIVE derived from the installation (step 2,
**Fetch OpenDRIVE**) is copied from that original, so it is CARLA's town and
not the last run's map. A run on a map that ships no `.xodr` captures the
OpenDRIVE from the world it loaded; when a run overwrote the town's file, the
capture copies the saved original (`.orig`) instead of the world, whose roads
are then that run's (#3485). A run that installs its own map
(`overwrite_xodr`) captures nothing. To give CARLA its own roads back, copy the `.orig`
over the installed file. The install is a single rename, and is skipped when
the file already holds the same bytes, so a task of a SLURM batch loading the
map on the same installation meanwhile never reads half a file.

The `.orig` is what the installed file held at the first overwrite that
found no `.orig`. An installation a run overwrote before the framework kept
one has no original left, and its `.orig` -- taken at the next overwrite --
is that run's map, which every later derived copy is then taken from. Reinstall
the asset and **delete the `.orig`** (reinstalling alone leaves it, and it is
never replaced), along with any `.derived/` copy fetched from the overwritten
installation; do the same after upgrading CARLA, whose own file may change.

Whatever it comes from is cached under `.derived/` beside the map, so it is
fetched once, as `.derived/<repository>-<hash>/<path>/<MAP_NAME>.xodr`. The
directory is keyed on the repository (its name, and a hash of its URL) as well
as the map's path in it, so two repositories that both keep their map at
`map/` never share an OpenDRIVE. It is not keyed on the ref: the file is read
out of CARLA, so it belongs to the CARLA town rather than to a revision of the
repository, and a branch that moves does not have it fetched again (fetch it
again with **Fetch OpenDRIVE** when the town itself changed). Only
`<MAP_NAME>.xodr` is read from there -- the map directory's name (the
repository's for a map at its root), or `map.name` when that differs --
never any other `.xodr` lying beside it.
A cache written before this layout is simply fetched again. So is the
OpenDRIVE of a map at a repository root that was captured before such a
map was named after its repository: it was kept as
`.derived/<repository>-<hash>/root/repo.xodr`, which is no longer read
unless `map.name` is `repo`, and can be deleted (#2681). A scenario the editor
saved before then still carries `map.name: repo`: fetch its map again (or set
`map.name`) to take the repository's name.

**You do not need it to write a scenario.** A scenario is written against
Lanelet2 — a spawn, a goal and a constraint search all name lanelets — so
the editor's map and a constraint sweep work with no OpenDRIVE and no CARLA
anywhere. The editor's preview is a run, on mini-carla, and needs it: the
editor ships Town10HD_Opt's, and takes any other map's `.xodr` with its `.osm`.
A *run* on CARLA needs it too, and a run has CARLA: `ScenarioQueue` writes the
loaded world's OpenDRIVE into the cache the first time a scenario runs on it.

To fetch it ahead of time, use **Fetch OpenDRIVE** in the Scenario inspector
(a CARLA port outside 1-65535 is refused beside the form, before anything
connects), or:

```python
from autoware_carla_scenario.maps import ensure_xodr, resolve_map

ensure_xodr(resolve_map(uri), host="localhost", port=2000)
```

## A map with only an OpenDRIVE file

A map is often an OpenDRIVE file and nothing else (`map.xodr_path` set,
`map.lanelet2_path` null). A run then reads the Lanelet2 map roadgen converts
that OpenDRIVE to -- the conversion a driver policy's map set uses
(`driver.map_dir`, [Driver interface](driver_interface.md#the-map-as-files)) -- for everything
the framework does on Lanelet2: the `MapManager`, spawn snapping, routes and
the lanelet conditions. It is converted once, under the cache's
`.derived/lanelet2_from_opendrive/<name>-<hash>/lanelet2_map.osm` (named by the
OpenDRIVE's content, and converted again only by another roadgen), and read
from its `local_x` / `local_y` tags (`local_xy`): roadgen writes it in the
OpenDRIVE's own frame, so the two maps line up with no offset
(`MapManager.mgrs_offset` is `(0, 0)`). A sweep reads the same converted map,
from the same cache: `scenario-expand`, a `--multirun` batch, a `sweep.route`
search and the `LaneletConstraintSweeper` pick their lanelets on the map the
run then places vehicles on.

The conversion needs roadgen 0.77.0 or later, a dependency of the package on
Linux x86_64 and aarch64 (before 34.0.0, the `map` extra, which still resolves
and adds nothing). Earlier versions refuse an OpenDRIVE file whose lane links
name lanes that are not there or do not meet, as CARLA's Town03, Town05 and
Town07 do (before 0.48.0), and
leave a stop sign the OpenDRIVE draws no stop line for -- as CARLA writes a
converted map's -- without its `ref_line` (before 0.47.1), and write a straight
lanelet's bounds as their two ends (before 0.47.2): Autoware's path generator
then finds no vertex of a long straight lanelet near the ego and starts the
path at the next one, past a stop line at its start. Either way Autoware does
not stop for the sign. Versions before 0.69.2 likewise leave a traffic light's
lanes without a `ref_line` where the OpenDRIVE's stop lines cross only the other
lanes of their junction mouth, and versions before 0.77.0 write an OpenDRIVE
converted from a Lanelet2 map whose lanes can fold back off their road's
reference line round a tight corner. Without roadgen the run warns and goes on with no
Lanelet2 map, as it did before: a scenario placed on lanelets then fails, one
that is not still runs. A sweep that needs the map (a lanelet constraint or a
route search) is refused as an invalid sweep, saying the scenario names no
Lanelet2 map and that converting its OpenDRIVE needs roadgen.

Its lanelet ids are roadgen's, not those of any Lanelet2 map published for the
same roads: a scenario written for one does not run on the other by its ids.

The OpenDRIVE needs no usable `<geoReference>`: hand-written maps and
RoadRunner exports often have none, or an empty one. The converted map is then
anchored at latitude 0, longitude 0 (`MapManager.geo_origin` is `(0, 0, 0)`).
It is read from its local tags, so it lines up with the OpenDRIVE whatever the
origin: the origin only feeds the check of its nodes' lat/lon against those
tags. With no geoReference, or an empty one, roadgen writes the lat/lon about
(0, 0) too, and the two agree. With one that is present but not readable (a
PROJ string without `+lat_0`, say), roadgen writes them where that string puts
them, and the run warns that they disagree -- the map is still read in the
right place. A Lanelet2 map given with `map.lanelet2_path` still needs a
readable geoReference: without one, the run is refused.

## A map with only a Lanelet2 file

An HD map recorded for Autoware is usually a Lanelet2 map and nothing else. Of a
CARLA town, its OpenDRIVE is [taken from CARLA](#opendrive-comes-from-carla). Of
anywhere else there is none to take, and `map.generate_xodr` has roadgen convert
the Lanelet2 map to one:

```bash
uv run scenario scenario=my_scenario/default server=mini_carla \
  map.name=MyCity map.directory=/path/to/my_city map.generate_xodr=true
```

[mini-carla](mini_carla.md#maps) then drives on it under `map.name`. It is off by
default because a town's map looks the same and should keep the town's roads.
`map.xodr_path`, and an `.xodr` the map ships, win over it; one captured from
CARLA does not. CARLA itself is not given the roads: it has no meshes for them.
The run there loads `map.name` and reads the converted file as it would
`map.xodr_path`.

The map is converted once, in a second or two for a city district, under the
cache's `.derived/opendrive_from_lanelet2/<hash>/<map.name>.xodr`. The hash is of
the map's content, how it is read, and roadgen's version. It lines up with the
Lanelet2 map whatever its projection: an `MGRS` or `LocalCartesianUTM` map by the
`geoReference` roadgen writes, any other in the map's own frame. A
`LocalCartesian` or `TransverseMercator` map needs the `map_origin` of its
`map_projector_info.yaml`.

What the OpenDRIVE does not say as the Lanelet2 map does is logged as a warning
when it is converted. Know that:

- crosswalks, walkways and signs other than stop signs are left out of the
  OpenDRIVE (the framework still reads them from the Lanelet2 map);
- a road's lanes end square to it, so lanelets with skewed ends are moved there;
- one CARLA light can stand for several regulatory elements of the Lanelet2 map,
  such as a through lane's and a turning lane's: they cannot show different
  colours;
- a map with no two-way road is read as driving on the right.

## In the library

### Selecting a published map

```bash
uv run scenario scenario=cut_in/left map=town10hd_opt
```

`conf/map/town10hd_opt.yaml` is a normal map group whose `map.source` names the
published map at a pinned commit. Override it like any other key, but quote
the value twice: Hydra's override grammar refuses a `#` in an unquoted value,
and the shell removes its own quotes before Hydra reads the argument, so the
value's single quotes go inside the shell's double quotes:

```bash
uv run scenario map=town10hd_opt \
  "map.source='git+https://huggingface.co/datasets/OWNER/NAME@REF#maps/T'"
```

`map.xodr_path` and `map.lanelet2_path` still win where they are set, so a
single file can be overridden without abandoning the source.

`map.source`, `map.directory`, `map.lanelet2_path`, `map.xodr_path`,
`map.name` and `map.projector_type` are text: unset, null or blank leaves one
unset, and a number is read as its text, but a boolean
(`map.xodr_path=false`) or a list is refused before anything runs, naming the
key and the value, rather than read as a file or repository called `False`.
A `map.name` left unset takes the name of the map `map.directory`, `map.pack`
or `map.source` names; with none of them set, nothing names the CARLA map to
load, and the run is refused before anything starts, naming `map.name`, rather
than once CARLA is up (#4163).

### From Python

```python
from autoware_carla_scenario.maps import list_maps, resolve_map

for entry in list_maps("https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps@main"):
    print(entry.name, entry.uri)

hd_map = resolve_map(
    "git+https://huggingface.co/datasets/AutowareFoundation/carla-ue5-maps"
    "@main#autoware_maps/Town10HD_Opt"
)
hd_map.lanelet2_path   # -> Path to the .osm, downloaded if it was not there
hd_map.commit          # -> the revision it is at
```

`autoware_carla_scenario.maps` imports neither CARLA nor Lanelet2, so it is safe
to use from any process.

### From a local directory

A map that is on this machine but in no repository -- a copy handed over on a
USB stick, a map still being edited -- is named by its directory:

```bash
uv run scenario map=town10hd_opt map.directory=/path/to/autoware_maps/Town10HD_Opt
```

The directory is read exactly as a map directory in a repository is: its `.osm`
(`lanelet2_map.osm` when there are several), `map_projector_info.yaml`, and any
`.xodr` it ships (the one named after the directory when there are several).
It may name the `.osm` itself to pick one out of several;
that file is used whatever the case of its suffix (`Edited.OSM`), and is never
swapped for another `.osm` beside it. A directory itself is searched for
`*.osm` and `*.xodr` with the case matched exactly, as a repository is.
Nothing is cloned and no revision is recorded, so such a map cannot be pinned.
A relative directory is read from the working directory, and one spelled
through `..` (`map.directory=..`) is named after the directory it climbs to,
not `..`: what `..` climbs to is resolved, and a link after it is kept as
written. A `..` after a directory that does not exist is reported, not
climbed past.

`map.directory` wins over `map.source`, which is what lets a run be pointed at a
local copy without first clearing the source its map group selects.
`map.xodr_path` and `map.lanelet2_path` still win over both.

An OpenDRIVE taken from CARLA for it is cached under
`.derived/local/<name>-<hash>` in the map root rather than written into the
directory, which may well be read-only.

```python
from autoware_carla_scenario.maps import resolve_directory

hd_map = resolve_directory("~/maps/Town10HD_Opt")
hd_map.lanelet2_path   # -> ~/maps/Town10HD_Opt/lanelet2_map.osm
hd_map.local           # -> True
```

## In the editor

**Map library** in the header browses a repository and lists every map in it.
Each one either starts a new scenario or, when you arrived from a draft, becomes
that scenario's map. A directory holding several `.osm` and none named
`lanelet2_map.osm` is listed with one of them picked out in its source; one
holding several `.xodr` and none named after the directory, which no source can
resolve, is listed with the reason and no button to use it (where the
directory is already checked out, a `.xodr` that is a link out of it does
not count, as for the resolver).

The Scenario inspector carries the same thing per scenario: the source, whether
it is downloaded and whether it is pinned, and buttons to download, refresh, pin
and fetch OpenDRIVE.

Its **Map directory** field is `map.directory`. Setting one clears the Lanelet2
and OpenDRIVE file fields unless they were edited in the same change, and takes
the CARLA map name from the directory. The editor only reads a map from inside
`SCENARIO_EDITOR_MAP_ROOTS` (the working directory unless set) or the map cache --
to draw it, and to parse its Lanelet2 and OpenDRIVE files for a lanelet search,
a derived lanelet, a spawn offset or an area -- so a directory elsewhere has to
be added to `SCENARIO_EDITOR_MAP_ROOTS` to be previewed.

A scenario whose map is a source or a directory is exported with a map group of
its own, `conf/map/<id>_map.yaml` inside the package, setting every `map` key
(the paths the document leaves empty as `null`, `overwrite_xodr: false`, its own
`no_3d_model_lanelet_ids`), and runs with `map=<id>_map`. Selecting a built-in
group instead would put that group's map under the scenario: the `map` group is
composed after the scenario's config, and its explicit paths win over a source.
A run that does -- including one that leaves `map=` out and gets the default
group -- is refused before anything starts, naming `map=<id>_map`: its
`map.name`, or its `map.source` when no `map.directory` is set, is not the
document's
([Running an authored scenario](scenario_editor.md#running-an-authored-scenario)).

The group never installs an OpenDRIVE into CARLA (`overwrite_xodr: false`),
even when the document names its own `.xodr`: that file is what the run reads
the road geometry from, and replacing the simulator's road network is an
opt-in only the built-in `nishishinjuku` group makes, for CARLA assets that ship
without one. A map whose CARLA assets need it installed is run with
`map.overwrite_xodr=true` on the command line.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| `git is not installed` | The cache clones with `git`; install it (and git-lfs), or name a local copy with `map.directory`. A packed scenario image has no git: see [Maps from a repository](docker.md#maps-from-a-repository). |
| A cached map file is cut short or was edited | **Refresh** the source: the files of its directory that differ from the commit are checked out again. |
| A map resolves but the `.osm` is a few hundred bytes | git-lfs did not pull it. Install `git-lfs`, then **Refresh**. |
| `is a git-lfs pointer, not a map` / `is a git-lfs pointer, not the file's content` | The `.osm`, or the `.xodr` or `map_projector_info.yaml`, named is a git-lfs pointer: its content was never pulled. Run `git lfs pull` where it came from, or **Refresh** a source. |
| `holds git-lfs pointers in place of its map files, and git-lfs is not installed` | The map keeps its files in LFS. Install `git-lfs` (and put it on `PATH`), then resolve it again. |
| `is ambiguous in` / `names no branch, tag or commit in` | An abbreviated commit hash matches several commits, or none of the remote's branches and tags. Write more of it, or the full hash. |
| `does not name a directory in the repository` | The `#path` is wrong for that ref. Browse the repository in the Map library. |
| `is not a usable map path` | The `#path` has a control character, or an empty, `.` or `..` component. Write it as `DIR/SUBDIR`. |
| `names a link to a directory outside the repository` | The `#path` is a symlink leading out of the checkout. Point it at the real directory. |
| `holds several Lanelet2 files` / `holds several OpenDRIVE files` | The map directory has several `.osm` and none is `lanelet2_map.osm`, or several `.xodr` and none is named after the directory (after the repository, for a map at its root). Point the source at one `.osm`; keep one `.xodr`, or name the map's own after the directory. |
| `<name>.osm does not exist` / `<name>.osm is a link out of its directory` | The `#path` names a `.osm` the map directory does not have (renamed upstream, a typo), or one that is a symlink out of it. It is never swapped for another `.osm` beside it. Point the source at the map's real file, or at its directory. |
| `map directory cannot be read` | The `#path` names a directory the process cannot look at under the map root: a path component longer than the file system allows, a permission it lacks, or an I/O error. The editor shows the map as not downloaded. |
| A map's `.xodr` or `map_projector_info.yaml` is ignored (for the descriptor, `Ignoring .../map_projector_info.yaml` in the log) | It is a symlink to a file outside the map directory, a dangling link, or a link to a directory. Copy the file into the map directory. |
| `OpenDRIVE road '<id>': <geometry> length='inf' is not a finite number` / `... is beyond 1e+06 m (ROAD_LENGTH_LIMIT_M)` when the map loads | A road of the `.xodr` has a `<geometry>` (or its shape, or an `<elevation>`) holding a number that is not finite, or a geometry starting, running or a plan view spanning more than 1000 km, which no real road does: the file is broken (a typo, an exporter's overflow). Fix the road the message names; the map is refused when it is loaded rather than when a measurement first samples that road (#4093). |
| A pinned source re-clones on a machine that has the map | Expected: a pinned source never trusts an unpacked directory, because it records no revision. |
