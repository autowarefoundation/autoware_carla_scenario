# `pack-scenario-image`

Build a container image for a scenario package generated with `scenario-new`,
with its CARLA client -- typesafe_carla, a Python package over a native
library its wheel carries, so nothing is compiled -- built in.

This directory is self-contained — `action.yml`, the `Dockerfile`, the
build-context assembler and the smoke test all live here — so the action is
meant to be referenced from other repositories:

```yaml
- uses: actions/checkout@v4

- uses: autowarefoundation/autoware_carla_scenario/.github/actions/pack-scenario-image@vX.Y.Z
  with:
    scenario-package-path: my_scenario_package
    image: ghcr.io/my-org/my-scenario
    push: "true"
```

Your repository needs to contain only your scenario package: the framework
comes from the ref you reference the action by, so pin a release tag
(`vX.Y.Z`) for a reproducible framework version. If your package pins the
framework (`autoware-carla-scenario==X.Y.Z`), that pin has to match the ref:
the image's framework is pinned to the ref's build, so a different version
fails the build. Push to a registry with
`docker/login-action` first; this action does not handle credentials. The
image is pushed only after its smoke test passed: the action builds and tests
it locally, then pushes the same build from the builder's cache.

The virtualenv ships as four layers -- the CARLA client (typesafe-carla, with
its native library), the rest of the
framework's dependency closure, the framework wheels, the scenario -- ordered
so that rebuilding a scenario against an unchanged lock and framework leaves
the first three untouched, and pulling the new image transfers only the last.

The runtime image carries no apt packages, git and git-lfs included, so it
cannot fetch a map named by `map.source`: mount the map (`map.directory`) or a
map cache filled on the host, as
["Maps from a repository"](../../../autoware_carla_scenario/docs/docker.md#maps-from-a-repository)
shows.

Inputs, outputs, sizing, and how to build the same image by hand are documented
in [`autoware_carla_scenario/docs/docker.md`](../../../autoware_carla_scenario/docs/docker.md).
