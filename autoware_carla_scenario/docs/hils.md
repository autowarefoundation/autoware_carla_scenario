# HILS: ECUs in the Loop

`scenario-hils` is a hardware-in-the-loop bridge. It is **a resident process**
on the HILS PC wired to the ECUs under test, independent of the scenario
runner. It follows the ego of a scenario run in CARLA and sends the ECUs what
their real sensors and buses would deliver: CAN frames, a GNSS receiver's
output, a LiDAR's UDP packets, camera frames. It initializes and finalizes the
ECUs around each scenario, and hands what they command back to the run, which
drives the ego with it. The ECU traffic goes through
[hilspy](https://github.com/autowarefoundation/hilspy) (a Rust core with a thin
Python layer).

```mermaid
flowchart LR
    subgraph sim["Simulation host"]
        runner["scenario runner<br/>ego.entity=hils<br/>(ticks the world)"]
        carla[("CARLA server")]
        runner -- typesafe_carla --> carla
    end
    subgraph hils["HILS PC: scenario-hils (resident)"]
        bridge["HilsBridge<br/>(a second CARLA client, never ticks)"]
        canvas["carla_canvas renderer<br/>(optional)"]
        hilspy["hilspy channels"]
        bridge -- "sensors (listen)" --> canvas
        bridge <--> hilspy
    end
    carla -- "ticks, ego state, sensor data" --> bridge
    runner <-- "TCP :7700<br/>start / ready / command / disconnect / reconnect / end / ended" --> bridge
    hilspy <-- "can:// dbc<br/>(inputs: ECU commands)" --> ecu1["ECU: vehicle CAN"]
    hilspy -- "tcp:// sbf, serial:// nmea" --> ecu2["ECU: GNSS input"]
    hilspy -- "udp:// lidar:MODEL" --> ecu3["ECU: LiDAR driver"]
    hilspy -- "v4l2://" --> ecu4["ECU: camera input"]
```

The bridge is a CARLA client of its own: it waits for the runner's ticks
(`World.wait_for_tick`), so it works with the runner's synchronous mode, and
it never ticks the world itself. One `scenario-hils` serves scenario after
scenario, a whole batch, for as long as it runs.

A scenario's life, with `ego.entity=hils`:

1. The runner connects to the bridge (`hils.host`, `hils.port`) and waits
   for its greeting (`hils.connect_timeout_s`), then spawns the ego: the
   bridge knows a run is connected before the ego appears, and keeps the ECUs
   idle meanwhile. After the warm-up ticks and the init actions it sends
   `start`, with the ego's actor id; `hils.ready_timeout_s` counts from then.
   A run that fails before its `start` sends no `end`, and keeps the
   connection until it has destroyed its ego, so the bridge starts nothing.
   The bridge cannot tell such a connection from a health check: once it is
   gone, an ego still in the world (a run that died outright) starts a
   scenario of the bridge's own, as with no run connected. A bridge that
   cannot be reached, or does not greet in time, does not stop the spawn:
   the run fails when its ego comes up, before any `start`.
2. The bridge starts the devices' periodic messages (one hilspy refuses --
   no `period` and no cycle time in the DBC, a misspelled message or field
   -- fails the run with an `error` naming it: the messages already started
   stop and the scenario does not start), runs the
   `scenario_start` steps (wake the ECUs, wait until they say they are ready)
   and then attaches its sensors to the ego, so the ECUs get no sensor data
   measured before the scenario is live (a sensor that fails to attach fails
   the run). Then it runs the `warmup` steps
   with the sensors streaming (wait until the ECUs are ready to drive: an
   automated driving stack localized, routed and engaged). The runner ticks
   the world meanwhile, holding every vehicle still, until the bridge answers
   `ready` -- or fails the run when a step fails or nothing comes within
   `hils.ready_timeout_s`. The scenario's clock starts then: this wait is the
   run's warm-up, as for an ego whose stack comes up over ROS 2.
3. Every tick the ego's state goes to the ECUs; whenever an ECU sends a
   command message (`inputs`), the bridge forwards the command and the runner
   applies it to the ego. The first goes out with `ready` if the ECUs sent
   one since `start` (during the `scenario_start` and `warmup` steps: the
   newest), else when it comes. What they sent before -- a last command after the previous
   scenario ended, as an ECU powers down -- is dropped when `start` arrives,
   so the ego brakes until a command of this scenario's comes.
4. When the scenario ends the runner sends `end`; the bridge removes its
   sensors, runs the `scenario_end` steps, stops the periodic messages and
   answers `ended`. A run that goes away mid-scenario ends it as well; a
   connection that sent no `start` (a health check, say) leaves a scenario
   the ego appearing started running.

A message that cannot be sent on the link ends the link: either side gives a
peer that does not read 10 s to take it, and a send that fails or times out
may have written part of its line, so nothing is sent after it. When the
bridge's send fails, it shuts the connection down and counts the run as gone
(ending its scenario, as above), and the run fails with "The HILS bridge
closed the link"; when the run's own send fails, the run fails with "The HILS
bridge's link failed" and the reason.
Waiting for what the peer sends never shortens or lengthens that 10 s.

The bridge answers a run on the connection it asked on, and only while that
connection lasts: a run that gives up while the bridge is still starting its
scenario (`hils.ready_timeout_s`) and is followed by the next run at once never
has its `ready`, `error` or the ECUs' commands sent to that next run; the
bridge ends the abandoned scenario, and a `start` whose run has already gone
starts nothing.

Without a run connected (any other `ego.entity`), the bridge streams the ego to
the ECUs all the same, and the ego appearing and disappearing start and end the
scenario; the ECUs' commands then go nowhere. While any connection is open,
only a `start` starts a scenario, so each run wakes the ECUs and runs `warmup`
once; a connection that goes away without one (a health check) leaves the ego
appearing to start a scenario again. The ego of a run that went away after its
`start` -- it failed, or ended -- can stay in the world a while; it does not
start a scenario, but an ego spawned after it does.

## Running it

The bridge comes with the package: hilspy is one of its dependencies, so a
plain `pip install autoware-carla-scenario` (rosdep's
`python3-autoware-carla-scenario-pip` key, too) has it. The `hils` extra
is kept for the commands below and adds nothing. With
[uv](https://docs.astral.sh/uv/), one command installs it in a cached
environment and runs it:

```bash
# Write a commented example configuration and edit it.
uvx --from 'autoware-carla-scenario[hils]' scenario-hils --example > hils.yaml

# Check it: what each device sends, nothing opened.
uvx --from 'autoware-carla-scenario[hils]' scenario-hils hils.yaml --check

# Run it, until Ctrl-C or SIGTERM.
uvx --from 'autoware-carla-scenario[hils]' scenario-hils hils.yaml

# Sensors rendered by carla_canvas (`canvas:` in hils.yaml).
uvx --from 'autoware-carla-scenario[hils]' --with 'carla-canvas[client]>=0.2' \
    scenario-hils hils.yaml
```

`--host`, `--port`, `--role-name` and `--listen` override the file's CARLA
address, ego and run link; a `--port` outside 1-65535 is a usage error
(exit 2), as is an empty `--host`, `--role-name` or `--listen` (the run link
is turned off only by `runner.listen: null` in the file). In a checkout,
`uv sync --dev` installs hilspy and `uv run scenario-hils hils.yaml` runs it.

Then run scenarios with the ego driven by the ECUs, on the same CARLA server:

```bash
uv run scenario ego.entity=hils hils.host=hils-pc
```

| `hils.` setting | Default | |
| --- | --- | --- |
| `config` | `null` | a bridge configuration the run serves itself, with no `scenario-hils`: for [virtual ECUs](#virtual-ecus). `host` and `port` are then unused, and the times below are simulated time |
| `host`, `port` | `localhost`, `7700` | the bridge's `runner.listen`; an IPv6 host without brackets (`hils.host=::1`); with brackets, quote it (`'hils.host="[::1]"'`), or Hydra reads `[::1]` as a list; the port is a whole number from 1 to 65535 |
| `connect_timeout_s` | `10.0` | reaching the bridge; at most `1e6` |
| `ready_timeout_s` | `60.0` | its `scenario_start` and `warmup` steps together (wall clock): raise it to cover the steps' timeouts when they add up to more; at most `1e6` |
| `end_timeout_s` | `30.0` | its `scenario_end` steps (wall clock): past it the run warns and goes on, and the bridge runs the rest of them on its own; with `config`, which runs them inside the run, the waits left are skipped and their sends still go; at most `1e6` |
| `stale_s` | `0.5` | a command older than this (wall clock) is stale |
| `on_stale` | `brake` | `brake`, or `hold` the last command, once stale; before any command the ego brakes |

A null `hils.` setting is its default; an empty `host` is refused, and so is a timeout that is not a number (`true`, `"10"`).

### Setting up the HILS PC

The virtual devices the bridge writes to must exist before it opens them: a
`can://vcan0` device needs the interface `vcan0`, a `v4l2:///dev/video10`
camera the v4l2loopback device `/dev/video10`. `--setup` creates them from the
configuration: it derives the variables of
[hilspy](https://github.com/autowarefoundation/hilspy)'s ansible playbooks (shipped in
the hilspy wheel, `hilspy/ansible/`, from hilspy 0.17) from the `devices`, and
runs them on this PC through
[ansible-runner](https://docs.ansible.com/projects/runner/en/latest/). They need a
Debian or Ubuntu host and sudo (its password is asked for once, when needed),
and are idempotent: run `--setup` again after editing the devices.

The playbooks keep the PC's whole set of vcan interfaces and v4l2loopback
devices: each run makes it the set it is given, deleting the vcan interfaces
it does not name and reloading v4l2loopback with only its cameras. With
several bridges on one PC (one per ego, see [Limitations](#limitations)), run
`--setup` (and `--setup-vars`) once with every bridge's configuration, which
sets up the devices of all of them; `--setup` with one bridge's configuration
would remove the others' devices.

```bash
uvx --from 'autoware-carla-scenario[hils-setup]' scenario-hils a.yaml b.yaml --setup
```

The interfaces are those of every configuration (one that two configurations
name is set up once, FD if one of them makes it so), and the cameras those of
every configuration: a `/dev/videoN` that two configurations' cameras use, or
one file named twice, is refused with status 2 before anything runs. A run of
the bridge itself takes one configuration; several are refused (status 2).

```bash
# What --setup would run, as JSON: each playbook and its variables.
uvx --from 'autoware-carla-scenario[hils-setup]' scenario-hils hils.yaml --setup-vars

# Show what would change (ansible --check --diff), change nothing.
uvx --from 'autoware-carla-scenario[hils-setup]' scenario-hils hils.yaml --setup --check

# Create the devices, now and at every boot.
uvx --from 'autoware-carla-scenario[hils-setup]' scenario-hils hils.yaml --setup
```

| Device `url` | Playbook | Variables |
| --- | --- | --- |
| `can://vcanN` (`?fd`: CAN FD) | `vcan.yml` | `vcan_interfaces: [{name: vcanN, fd: ...}]`: the `vcan` module, the interface with the CAN FD MTU (72) or the classic one (16), kept by the systemd unit `hilspy-vcan.service`; an interface that two devices share is FD if one of them is; one no longer named is deleted, while another vcan interface is named (with none named, `vcan.yml` does not run and the interfaces stay) |
| `v4l2:///dev/videoN` | `v4l2loopback.yml` | `v4l2loopback_numbers: [N, ...]`, `v4l2loopback_labels: [<device name>, ...]` (cut to 31 bytes, `"` and `,` made `_`): v4l2loopback (DKMS) and its devices with `exclusive_caps`, and the user who ran it (`SUDO_USER`) in the `video` group; a device no longer named is removed, while another camera is named (with none named, `v4l2loopback.yml` does not run and the devices stay) |
| anything else | -- | left alone, and listed as such: a CAN adapter (`can://can0`: its bitrate is the adapter's), the network of `udp://` and `tcp://` devices, a serial port |

For the example configuration:

```console
$ scenario-hils hils.yaml --setup-vars
{
  "vcan.yml": {
    "vcan_interfaces": [{"name": "vcan0", "fd": false}]
  },
  "v4l2loopback.yml": {
    "v4l2loopback_numbers": [10],
    "v4l2loopback_labels": ["front_camera"],
    "v4l2loopback_exclusive_caps": true,
    "hilspy_user": "hils"
  }
}
```

A `v4l2://` path that is not `/dev/videoN` or a `vcan` name Linux does not
take (at most 15 letters, digits, `_`, `.` or `-`) stops `--setup` with
status 1 before anything runs. Two cameras on one device in one configuration
are refused when the file loads, with status 2, as every command refuses
them. The cameras need nothing more: hilspy's published Linux wheels have
`v4l2://` (from 0.19.5; this package requires 0.24). With ansible of your own
(another inventory, a fleet of HILS PCs), run the playbooks with the variables
`--setup-vars` prints.

### Keeping it resident

The bridge waits for a CARLA server that is not up yet, and for runs, for as
long as it runs -- a server that goes down or restarts meanwhile is waited for
again, and a run that starts while it cannot be reached gets an `error` (its
run fails, with the reason the last attempt to reach CARLA failed) rather than
no answer. A connection attempt in progress is waited out first, so the error
comes within `carla.timeout`: keep `carla.timeout` below the run's
`hils.ready_timeout_s` for the error to reach the run before it gives up.
Ctrl-C or SIGTERM end a running scenario (its `scenario_end` steps), run the
`shutdown` steps and close the devices. A step that waits (a `wait` or a `sleep`) in any phase but `shutdown` ends at once on SIGTERM rather
than wait out its timeout: a stop during `startup` ends the startup steps (the
bridge does not reach CARLA), one during `scenario_start` or `warmup` fails the
run's start, and in `scenario_end` the waits left are skipped while its sends
still go. The `shutdown` steps always run whole.
The bridge takes the `runner.listen` address before the `startup` steps: one
it cannot listen at (a port in use) ends `scenario-hils` with status 1 and a
one-line error before anything reaches the ECUs, and no `shutdown` step is sent
either. So does a device that cannot be opened (a `vcan` interface that is not
there, a missing DBC file, an option its codec does not take): the devices
opened before it are closed again. A systemd unit keeps it
up across reboots:

```ini
# /etc/systemd/system/scenario-hils.service
[Unit]
Description=scenario-hils (HILS bridge)
After=network-online.target

[Service]
User=hils
ExecStart=/home/hils/.local/bin/uvx --from 'autoware-carla-scenario[hils]' scenario-hils /etc/scenario-hils/hils.yaml
Restart=on-failure
KillSignal=SIGTERM
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
```

A failing `startup` step stops the bridge with status 1 (systemd restarts it).

### Exposure

The run link has no authentication: anyone who can reach `runner.listen` can
start and end runs on the ECUs and read the commands they send. Its default,
`0.0.0.0:7700`, is every interface, so bind it to the interface that faces the
scenario runner (or to `127.0.0.1` when the runner is on the same machine), or
firewall the port so only the runner reaches it. Listening on an address that
is not a loopback one, `scenario-hils` says so on stderr when it starts.

## Configuration

One YAML file describes everything. Relative paths in it (the `canvas` file,
a codec's file, a `profiles` option) are relative to the file. Unknown keys
are refused, so a typo fails at start-up instead of being ignored, and so is a
key a mapping gives twice -- a `port` repeated under `carla`, or a device block
copied under the same name -- which YAML would read as the last of the two,
dropping the first without a word. Keys are compared as YAML reads them, so
`1005` and `0x3ED` are one key. A mapping's own key still overrides one a `<<`
merge key brings in. Keys that a device's `options` or a sensor's `attributes`
would read as the same text, such as `1` and `'1'`, are refused too.

```yaml
carla: {host: sim-host, port: 2000, timeout: 10.0}
ego: {role_name: Ego, wait: 120.0}
canvas: canvas.yaml        # optional
clock: simulation          # or wall
devices:
  vehicle_can: {...}
  lidar_top: {...}
```

| Key | Default | |
| --- | --- | --- |
| `carla.host`, `carla.port` | `localhost`, `2000` | the CARLA server the scenario runs on; the port is a whole number from 1 to 65535 |
| `carla.timeout` | `10.0` | seconds (positive, at most `1e9`, the CARLA client's limit), for RPCs and for each tick |
| `ego.role_name` | `Ego` | the runner's ego |
| `ego.wait` | `120.0` | seconds (not negative; wall clock) without an ego -- since the bridge reached CARLA, or since the last scenario ended -- before a warning, logged once a wait (it keeps waiting) |
| `canvas` | none | a carla_canvas configuration: see [carla_canvas](#sensors-rendered-by-carla_canvas) |
| `clock` | `simulation` | the devices' time: see [Time](#time) |
| `runner.listen` | `0.0.0.0:7700` | where runs with `ego.entity=hils` reach the bridge, with no authentication ([Exposure](#exposure)): `host:port` or `host` (port 7700); an IPv6 address in brackets, `"[::1]:7700"` or `"[::]"` (quoted: unquoted, YAML reads `[...]` as a list). `"[::]"` also takes IPv4 where the OS supports dual-stack sockets (Linux, by default); elsewhere it is IPv6 only and `0.0.0.0` is for IPv4. An IPv6 address without brackets, such as `::1`, is all host, on port 7700: `fe80::1:7700` is not port 7700 of `fe80::1`. The port is a whole number from 0 to 65535 (0 picks a free one), checked when the file loads; `null`: no run link (an empty `""` is refused) |
| `commands.mode` | `control` | how the ECUs' command drives the ego: see [ECU to simulation](#ecu-to-simulation) |
| `devices` | | one entry per device, by name |
| `lifecycle` | none | steps around the bridge and each scenario: see [Lifecycle](#lifecycle) |

A null setting is its default, as a missing one is (`carla: {port: null}` is
port 2000), but for `runner.listen`, whose null turns the run link off.
`carla.host`, `ego.role_name` and `runner.listen` refuse empty text, as
`--host`, `--role-name` and `--listen` do.

Names, addresses and raw bytes are text. YAML 1.1, which the bridge reads,
turns some unquoted values into something else: `0102` is the octal number 66,
`1:30` is 90, `on`, `off`, `yes` and `no` are booleans, and many numbers
with an exponent are text (`1e-3`, `2e1`, `1.0e3` and `-.5e3` are text,
`1.0e-3` is a number), so a constant `brake: 1e-3` would name a field
instead. What was written is then lost, so the bridge refuses these forms anywhere in the file, field values and codec
options included, naming the line and the key (write `true`/`false`, a
decimal or `0x` number, `1.0e-3`, or quote the text). `0x7DF`, `1.5`,
`1.0e-3` and `true` mean what they say and are taken.

Where text is expected, a value YAML reads as a number or a boolean is also
refused (`carla.host: 10.0` is the number 10.0) and must be quoted. This
covers device names, `url`, `codec`, field names (a DBC signal called `On` is
written `"On": 1`), `signal:` and `field:`, `carla.host`, `ego.role_name`,
`runner.listen`, `canvas`, `clock`, `commands.mode` and a raw frame's `data`.
Message, input and step names also take a whole number, as its decimal text
(RTCM's `name: 1005`). Field *values* and `id` are numbers and stay unquoted
(`id: 0x7DF`).

The numbers the bridge itself uses are checked as well, naming the key:
`carla.port` is a whole number from 1 to 65535 (`2000.7` is refused, not
truncated); every duration -- `carla.timeout`, `ego.wait`, a message's
`period`, a step's `sleep` and a wait's `timeout` -- is finite (YAML's `.inf`
and `.nan` are refused), `ego.wait` and `sleep` are not negative and the others
are positive, `carla.timeout` at most `1e9`; and a field's `scale` and `offset`, a sensor's `transform` and
its `intensity_scale` are finite, as is a number a `wait`'s fields wait for
(`.nan` matched any number, and an integer too large for a float, `10**400`,
raised an `OverflowError` in the bridge).

A device is one hilspy channel: `url` (the transport), `codec` (`raw` when
omitted) and `options` (codec options), exactly what `hilspy.open(url, codec,
**options)` takes. The `url` is non-blank text, and the `codec` a name
(`raw`, `nmea`, ...) or a name and its argument (`dbc:vehicle.dbc`,
`lidar:vlp16`): an empty or blank `url`, an empty `codec` and a `dbc:` with
nothing after the colon are refused when the file loads, naming the key and
the value (`devices.vehicle_can.codec: expected an argument after the colon
..., got 'dbc:'`), not passed on to hilspy. It has `messages` (periodic messages filled from the ego's
signals, sent while a scenario runs) and `inputs` (messages the ECU sends that
carry its command), **or** a `sensor` (a CARLA sensor on the ego whose
measurements it is sent). A device with neither still serves the lifecycle
steps (a power supply on a serial port, say).

A `raw` channel (the codec when omitted, in any case) carries bytes with no
name: hilspy's `raw` codec encodes no named message, and decodes none. So a
`raw` device's lifecycle steps send it raw `data` (and `id`), and its
`messages`, its `inputs`, a `send` with a `name` and a `wait` on it are refused
when the file loads, naming the key
(`devices.d.messages: the device's codec is raw: its messages have no name to
send periodically`), rather than fail at every start. Give such a device a
codec that names messages (`dbc:FILE`, `nmea`, ...).

### Message devices

Each message is sent periodically through the codec, and its fields are
updated from the ego on every tick:

```yaml
vehicle_can:
  url: can://vcan0
  codec: dbc:vehicle.dbc
  options: {ecu: VCU}          # send only what the VCU transmits
  messages:
    - name: VehicleSpeed
      period: 0.01             # seconds; omitted: the DBC's GenMsgCycleTime
      fields:
        Speed: $speed_kmh
        YawRate: {signal: yaw_rate, scale: 1.0, offset: 0.0}
        Gear: D
```

A field is

- a constant (`D`, `4`, `true`),
- `$name`: a signal (below), or
- `{signal: name, scale: k, offset: c}`: `signal * k + c`.

`$$` starts a constant that begins with `$`. `scenario-hils --signals` lists
the signals:

| Signal | Unit | |
| --- | --- | --- |
| `time`, `frame` | s, - | the world's elapsed seconds and frame |
| `x`, `y`, `z` | m | world position (CARLA's frame) |
| `roll`, `pitch`, `yaw` | deg | CARLA rotation |
| `heading` | deg | clockwise from true north, `[0, 360)` (below) |
| `latitude`, `longitude`, `altitude` | deg, deg, m | from the map's geo-reference |
| `latitude_rad`, `longitude_rad` | rad | as SBF's `PVTGeodetic` takes them |
| `velocity_north`, `velocity_east`, `velocity_up` | m/s | true north and east (below), up |
| `course` | deg | course over ground, clockwise from true north; 0 while the horizontal velocity is zero, whatever the heading (`$heading` is the heading) |
| `speed`, `speed_kmh` | m/s, km/h | magnitude of the velocity |
| `longitudinal_velocity`, `lateral_velocity`, `vertical_velocity` | m/s | vehicle frame: x forward, y left, z up |
| `longitudinal_acceleration`, `lateral_acceleration`, `vertical_acceleration` | m/s² | vehicle frame |
| `roll_rate`, `pitch_rate`, `yaw_rate` | deg/s | right-handed: `yaw_rate` positive turning left |
| `yaw_rate_rad` | rad/s | |
| `throttle`, `brake`, `steer` | - | the control last applied (`steer` positive right, as CARLA) |
| `hand_brake`, `reverse`, `gear` | - | 0 or 1, 0 or 1, CARLA's gear |

North is true north, as a GNSS/INS reports it, consistent with `latitude`
and `longitude`. CARLA's world -y is the map's *grid* north, which a
projected geo-reference turns from true north by the meridian convergence:
the fixture map's transverse Mercator about longitude 141, at longitude
139.69, puts grid north about 0.76 degrees west of true north, and a map
further from its central meridian, or at a higher latitude, several degrees.
On each tick the bridge geolocates a point a metre along world -y from the
ego, takes the true bearing of that step (WGS84) as the convergence there,
and turns `heading`, `course`, `velocity_north` and `velocity_east` by it.
`yaw`, `x` and `y` stay CARLA's. A map whose geolocation does not move along
y keeps grid north as north; without a geoReference CARLA geolocates about
(0, 0), where the two agree.

Any codec hilspy encodes with works. A GNSS receiver over TCP, as a
Septentrio receiver streams SBF:

```yaml
gnss:
  url: tcp://0.0.0.0:28784?listen
  codec: sbf
  options: {epoch: 0.1}        # date each block with its epoch's time of week
  messages:
    - name: PVTGeodetic
      period: 0.1
      fields: {mode: 4, latitude: $latitude_rad, longitude: $longitude_rad,
               height: $altitude, vn: $velocity_north, ve: $velocity_east,
               vu: $velocity_up}
    - name: PosCovGeodetic
      period: 0.1
      fields: {mode: 4, cov_latlat: 0.0025, cov_lonlon: 0.0025, cov_hgthgt: 0.01}
    - name: AttEuler
      period: 0.1
      fields: {heading: $heading, pitch: $pitch, roll: $roll}
```

`septentrio_gnss_driver` publishes a `NavSatFix` only from a `PVTGeodetic`
and a `PosCovGeodetic` of the same time of week (`tow`), so stream both at
the same period. The sbf codec's `epoch` option (seconds) rounds each block's
defaulted `tow` down to a multiple of it, as a receiver dates the blocks of
one epoch; without it, blocks sent a moment apart can carry `tow`s a
millisecond apart (likeliest on the wall clock), and the driver publishes no
fix for those epochs. It pairs them only with `septentrio_receiver_type: gnss`
and `publish.navsatfix` on. The covariances are in m² (here a 5 cm
horizontal, 10 cm vertical standard deviation).

or NMEA on a serial port:

```yaml
gps:
  url: serial:///dev/ttyUSB0?baud=115200
  codec: nmea
  options: {talker: GN}
  messages:
    - name: GGA
      period: 0.1
      fields: {latitude: $latitude, longitude: $longitude, altitude: $altitude,
               fix_type: Rtk, fix_satellites: 14}
    - name: RMC
      period: 0.1
      fields: {lat: $latitude, lon: $longitude, speed_over_ground: {signal: speed, scale: 1.943844},
               true_course: $course, status_of_fix: Autonomous}
```

hilspy's README lists the codecs and their message fields (DBC and FIBEX
networks, SOME/IP, SBF, NMEA, UBX, RTCM).

### Sensor devices

The bridge spawns the sensor on the ego (its `role_name` is the device's
name, so it cannot be `Ego`, `ego` or `hero` in any case, which the framework
reads as the ego), listens to it, and sends each measurement. A blueprint attribute is
text, a number or a bool; an empty value (YAML's null), a list or a mapping
is refused. A sensor that fails to attach is destroyed, not left on the ego,
and fails the run's start (its `error` names the sensor), so the ECUs never
run a scenario without the data they expect:

```yaml
lidar_top:
  url: udp://192.168.1.201:2368          # the ECU's LiDAR driver
  codec: lidar:pandar_xt32
  sensor:
    blueprint: sensor.lidar.ray_cast
    transform: {x: 0.0, y: 0.0, z: 2.0, roll: 0.0, pitch: 0.0, yaw: 0.0}
    attributes: {channels: 32, range: 120, points_per_second: 640000,
                 rotation_frequency: 10, upper_fov: 15, lower_fov: -16}
    intensity_scale: 255                  # CARLA's 0-1 intensity -> a byte

front_camera:
  url: v4l2:///dev/video10?format=BGRA&width=1280&height=720&fps=20
  sensor:
    blueprint: sensor.camera.rgb
    transform: {x: 1.5, z: 1.6}
    attributes: {image_size_x: 1280, image_size_y: 720, fov: 90}
    encoding: bgra
```

- **LiDAR** (`sensor.lidar.ray_cast`, with a `lidar:MODEL` codec: Hesai
  Pandar, Velodyne, Seyond and KOITO/Cepton models). CARLA measures the arc a LiDAR sweeps in one
  tick; the bridge gathers the arcs into whole revolutions (by
  `rotation_frequency` and the time between measurements, splitting the arc
  that completes one by each point's azimuth, so each covers the field of
  view once) and hilspy encodes each revolution into the model's UDP
  packets, paced over the revolution as the sensor streams them. A
  revolution is one sweep of `horizontal_fov` (360 degrees by default; CARLA
  turns the rays through azimuths [-fov/2, fov/2)), which may be anything in
  (0, 360], at `rotation_frequency` revolutions a second, which must be a
  finite positive number. A `sensor_tick` other than 0 is refused: CARLA sweeps only one
  world tick per measurement, so a LiDAR measured less often turns slower
  than its `rotation_frequency`. `dropoff_general_rate` (the proportion of
  points CARLA drops at random) and `dropoff_zero_intensity` (the probability
  a point of zero intensity is dropped) must be in [0, 1]: CARLA clamps
  neither, so `45` would empty every sweep without a word.
  `dropoff_intensity_limit`, an intensity threshold rather than a proportion,
  is passed as it is. Points go from CARLA's sensor frame (y right) to the
  sensor's (y left). Match `channels`, the field of view and
  `rotation_frequency` to the model. The codec dates each ray and paces a
  revolution's packets by its `rpm` option, not by the scan: the device's
  `rpm` is `rotation_frequency` times 60 (600 at CARLA's default 10 Hz)
  when left out, and one given that differs is refused.

  Seyond (Falcon-K1/K2, Robin-W, Robin-E1X, Hummingbird-D1) and Cepton
  (Nova, Nova Ultra, Vista-X90/X90 Plus/X120 Plus, Vista Ultra) sensors scan
  a field of view instead of rotating: each revolution the bridge gathers is
  one of their frames, so `rotation_frequency` is the frame rate (10 Hz for
  every profile) and the codec keeps the points in the model's field of
  view (set `horizontal_fov`, `upper_fov` and `lower_fov` to it, so CARLA
  casts no ray the sensor would not). The codec takes `frame_rate` as well as
  `rpm`: give at most one, which must be the sensor's
  `rotation_frequency`. A Robin-E1X or Hummingbird-D1 aims its points by its
  own factory angle table: pass the table the sensor serves with
  `angle_table` (a file, relative to the configuration), or a profile that
  embeds it with `profiles`. With `http: "HOST:8010"` the codec also answers
  the HTTP command API the Seyond SDK and ROS driver ask a sensor before they
  read packets (versions, frame rate, UDP ports, the angle table), so they
  read the bridge's stream as a live sensor ([hilspy's
  README](https://github.com/autowarefoundation/hilspy#lidar-hesai-velodyne-seyond-cepton)):

  ```yaml
  lidar_front:
    url: udp://192.168.1.10:8010
    codec: lidar:robin_e1x
    options: {angle_table: robin_e1x_table.bin, http: "0.0.0.0:8010"}
    sensor:
      blueprint: sensor.lidar.ray_cast
      transform: {x: 2.0, z: 1.8}
      attributes: {rotation_frequency: 10, channels: 64, horizontal_fov: 120,
                   upper_fov: 12.5, lower_fov: -12.5, points_per_second: 4000000}
  ```

  Nor are the attributes CARLA casts nothing with (or asserts on)
  accepted, and the bridge would otherwise send nothing without a word:

    - `channels` and `points_per_second` must be positive whole numbers,
      written as plain decimal integers (`640000`, or `640000.0`; not
      `6.4e5` or `1_000`, which CARLA reads only up to the first non-digit,
      as 6 and 1). `range` must be positive, and the lasers' elevations
      `-90 <= lower_fov < upper_fov <= 90` degrees (with one channel too,
      whose laser is at `upper_fov`), as for the
      [driver's LiDAR](driver_interface.md#lidar).
    - At the world's tick `dt`, CARLA casts
      `round(points_per_second * dt / channels)` points per laser, none when
      that rounds to 0, and turns `rotation_frequency * dt` revolutions. So
      `points_per_second` must be at least `channels / (2 * dt)` (640 for 64
      channels at 0.05 s), and `rotation_frequency` at most `1 / dt` (20 Hz at
      0.05 s), or each tick would go out as one revolution with some azimuths
      twice. These checks take CARLA's defaults for attributes left out
      (`channels` 32, `points_per_second` 56000, `rotation_frequency` 10,
      `upper_fov` 10, `lower_fov` -30). The configuration is checked at the
      runner's 0.05 s tick, and a sensor again when it is attached, at the
      tick of the world the bridge follows: one that fails there is not
      attached, and the run fails.
    - A revolution without points (only sky in view, a narrow field of view,
      `dropoff_general_rate` near 1) is not sent; the first measurement
      without points is logged.
- **Cameras** (codec `raw`) whose raw data is a BGRA image:
  `sensor.camera.rgb`, `sensor.camera.depth`,
  `sensor.camera.semantic_segmentation`,
  `sensor.camera.instance_segmentation` and `sensor.camera.normals`. Each
  image is one frame, in `encoding`: `bgra` (CARLA's raw image), `bgr`,
  `rgb`, `jpeg` or `png`. The other cameras (`sensor.camera.optical_flow`,
  `sensor.camera.dvs`) measure no image and are refused when the
  configuration is loaded.
  `v4l2://` makes it a V4L2 camera any client on the PC sees (a
  v4l2loopback device: hilspy's README, "Cameras");
  `udp://` or `tcp://` send the bytes.

  hilspy refuses every frame of another format or size than its `v4l2://`
  URL says, so the URL must match the sensor, and one that does not is
  refused when the configuration is loaded:

    - `format` is one that takes the frames `encoding` sends: `BGRA` (or
      `BGRx`, the same bytes) for `bgra`, `BGR` for `bgr`, `RGB` for `rgb`,
      `jpeg` for `jpeg` and `png` for `png` (in any letter case). Left out,
      hilspy reads `RGB`, so a `bgra` camera writes `format=BGRA`.
    - For the raw formats, `width` and `height` are given, and are
      the sensor's `image_size_x` and `image_size_y`: CARLA's 800 and 600
      when those are left out. A `jpeg` or `png` frame carries its own size,
      which hilspy scales to `width` and `height` when they are given.
    - Each camera has its own device: two `v4l2://` devices on one
      `/dev/videoN` are refused, as `--setup` refuses them.

### ECU to simulation

A device's `inputs` name the messages an ECU sends that carry the command
driving the ego, and which message field fills which command field:

```yaml
commands:
  mode: control                  # or ackermann
devices:
  vehicle_can:
    url: can://can0
    codec: dbc:vehicle.dbc
    inputs:
      - name: ControlCmd         # as the codec decodes it
        command:
          throttle: {field: AccelPedal, scale: 0.01}   # % -> [0, 1]
          brake: {field: BrakePedal, scale: 0.01}
          steer: {field: SteeringCmd, scale: -1.0}     # left-positive -> CARLA's right
      - name: GearCmd
        command: {reverse: {field: Reverse}}
```

An input is matched by the message's name, so its device's codec is one that
names messages (`dbc:FILE`, `nmea`, ...): a `raw` channel (the codec when
omitted) delivers bytes with no name, and `inputs` on one are refused when the
file loads (`devices.d.inputs: the device's codec is raw: its messages have no
name to drive the ego by`).

A command field is a message field (`AccelPedal`), a scaled one
(`{field: ..., scale: k, offset: c}`), or a constant. Several messages can each
fill part of the command; the bridge merges the newest values into one command
and forwards it to the run whenever an input arrives.

The bridge reads what an ECU sends as numbers. hilspy's `dbc:`, `fibex:` and
`someip:` codecs decode a signal with a value table (a DBC's `VAL_`, a FIBEX
text table) to its label by default (their `decode_choices` option), so the
bridge opens those devices with `decode_choices: false`: a
`ParkingBrake` with `VAL_ ... 0 "Released" 1 "Applied"` arrives as `1`, not
`"Applied"`, and `hand_brake: ParkingBrake` sets the hand brake. A device whose
`options` set `decode_choices` keeps its setting; with `decode_choices: true` a
labelled field is text, which no command field takes: it is left out (the ego
keeps the field's previous value) and logged once per command field, naming
the message field and its value. Sending is not affected: a message's or a
`send`'s field takes the label (`Gear: D`) or the number either way. The
fields:

| `commands.mode` | Fields | CARLA |
| --- | --- | --- |
| `control` | `throttle`, `brake` (0-1), `steer` (-1-1, positive right), `hand_brake`, `reverse`, `manual_gear_shift` (0/1), `gear` | `VehicleControl` |
| `ackermann` | `steer` (rad, positive right, as UE CARLA; negated for mini-carla, whose Ackermann steering is positive left), `steer_speed` (rad/s), `speed` (m/s; negative reverses), `acceleration` (m/s²), `jerk` (m/s³) | `VehicleAckermannControl` |

An `ackermann` `speed` is signed: CARLA's Ackermann controller engages reverse for
a negative target speed, once the vehicle is (nearly) standing still, and brakes to
a stop first when the vehicle is moving the other way. Any negative speed, however
small, asks for reverse: there is no deadband, so an ECU that means "stop" sends 0.

A value that is not finite (NaN or an infinity: a decoded IEEE-float signal, a
scale that overflows), or larger in magnitude than a 32-bit float holds (CARLA's
controls would make it an infinity), is dropped with a warning, as a missing
field is: the command keeps the field's previous value. A message none of
whose message fields gives a value (all NaN, say) refreshes nothing, its
constants included, so a constant does not keep the command fresh while the
ECU sends NaN; a message whose command is all constants still refreshes it
when it arrives. The run drops a non-finite field it receives too, and the
field takes its default. A constant, `scale` or `offset` must be finite. The
run clamps `gear` to a 32-bit integer.

The run applies the newest command every tick. One older than `hils.stale_s`
(the ECUs stopped sending) is stale: the ego brakes, or with
`hils.on_stale=hold` keeps the last command. The command is one, merged from
every input message: it is fresh while any of them arrives, so only a loss of
every command message makes it stale. When one message stops (cut, or its ECU
dead) while others still arrive, its fields keep their last values and the
others refresh. A command's age is measured from when the run reads it, at the
start of its tick's work after `world.tick()`: one that arrived during a slow
tick counts as up to a tick younger than it is, so a command goes stale up to
one tick period after `hils.stale_s`.

### Lifecycle

`lifecycle` lists steps for five moments:

| Phase | When | If a step fails |
| --- | --- | --- |
| `startup` | once, when the bridge starts (devices just opened, before CARLA is reached) | the bridge stops (status 1) |
| `scenario_start` | a scenario starts (the run's `start`, or the ego appearing); the periodic messages are already running, and the run waits for the steps; the sensors are attached after them (even when one fails), so no sensor data measured during the steps is sent; while they attach the clock follows the wall clock, as while steps wait | the run fails, with the step's error; so does a sensor that fails to attach |
| `warmup` | right after `scenario_start`, with the sensors attached and the world followed (the ego's state and the sensor data reach the ECUs as in the scenario; their commands are not applied yet, and the run holds every vehicle still); the run waits for these steps too, and its clock starts after them | the run fails, with the step's error |
| `scenario_end` | the scenario ends (the run's `end`, the run going away, or the ego disappearing); the sensors go before the steps (nothing they measure meanwhile is queued or sent), and the periodic messages stop after them | logged; the other steps still run |
| `shutdown` | once, when the bridge stops (Ctrl-C, SIGTERM) | logged; the other steps still run |

```yaml
lifecycle:
  startup:
    - send: vehicle_can                    # a message through the codec
      name: PowerMode
      fields: {Ignition: 0}
  scenario_start:
    - send: vehicle_can
      name: PowerMode
      fields: {Ignition: 1, Odometer: $x}  # signals are the ego's, at the start
    - wait: vehicle_can                    # for an ECU's message with these fields
      name: EcuStatus
      fields: {Ready: 1}
      timeout: 10.0
  warmup:                                  # the sensors stream meanwhile
    - wait: vehicle_can
      name: EcuStatus
      fields: {Engaged: 1}
      timeout: 60.0
  scenario_end:
    - send: diag_can                       # a raw frame: id and hex bytes
      id: 0x7DF
      data: "02 11 01"
    - sleep: 0.5
  shutdown:
    - send: power
      data: "4F 55 54 30 0A"
```

A raw frame's `data` is a quoted string of hex bytes, with or without spaces
(`data: "0102"` or `data: "01 02"`), or a list of byte values
(`data: [0x01, 0x02]`). Unquoted, YAML reads a hex string as a number (`0102`
is octal 66, `0x10` is 16), so the bridge refuses it rather than send other
bytes.
A `send` has either a `name` (and `fields`) or raw `data` (and `id`), never
keys of both: only a missing or null key counts as absent. A `send` with a
`name` goes to a device whose codec names messages: on a `raw` one it is
refused when the file loads (`lifecycle.startup[0]: device d's codec is raw:
its messages have no name to send; send data instead`), rather than stop the
bridge at `startup` or fail every run.
A raw frame's `id` is a whole number from 0 to 0xFFFFFFFF, what hilspy's
`Message` takes; another is refused at load.

A `wait` is satisfied by a matching message received since its phase began, so
an ECU that answers a `send` at once is not missed, nor is a matching message
that later ones of its name do not match (a one-frame `Ready: 1` pulse among
periodic `Ready: 0` status frames). While steps run the bridge
does not follow the world, and with `clock: simulation` its clock follows the
wall clock instead, so periodic messages keep flowing to an ECU that is being
waited on. A `wait` names the message, so a `wait` on a device whose codec is
`raw` (or omitted), whose messages have no name, is refused when the file loads
(`lifecycle.startup[0]: device d's codec is raw: its messages have no name to
wait for`) rather than time out at every run. A `wait`'s fields are matched as the
device decodes them: a value-table signal by its number (`fields: {Ready: 1}`),
or by its label (`fields: {Ready: Ready}`) on a device whose `options` set
`decode_choices: true` (see [ECU to simulation](#ecu-to-simulation)). A `wait`
that times out says what the newest message of its name had in the fields it
waited for (`can sent no EcuStatus with {'Ready': 'Ready'} within 10.0 s; the
last one had {'Ready': 1} ...`). `startup` and `shutdown` steps have no ego, so their fields are
constants.

### Communication loss

`CommunicationLossAction` reproduces a break in the communication path to an
ECU: the data it names -- a CAN frame, a LiDAR's or a camera's packets, a GNSS
receiver's stream -- stops, **for as long as the action runs**. The run asks
the bridge (`disconnect` on the link) when the action fires and asks it to
carry the data again (`reconnect`) when the action ends; the bridge stops it in
the device's hilspy channel (`Channel.disconnect`). The bus or socket stays
open and the device's other traffic carries on.

```python
from autoware_carla_scenario import CommunicationLossAction, ElapsedTimeCondition

# VehicleSpeed stops reaching the ECU for 2 s, 10 s into the scenario.
self.register_pre_tick(
    CommunicationLossAction(
        "vehicle_can",
        messages=["VehicleSpeed"],
        direction="to_ecu",
        duration=2.0,
        condition=ElapsedTimeCondition(10.0, label="at_10s"),
    )
)
# The top LiDAR's packets stop from 20 s until 25 s.
self.register_pre_tick(
    CommunicationLossAction(
        "lidar_top",
        condition=ElapsedTimeCondition(20.0, label="at_20s"),
        until=ElapsedTimeCondition(25.0, label="at_25s"),
    )
)
```

| Argument | Default | |
| --- | --- | --- |
| `device` | `None` | the configuration's device; `None` for every device |
| `messages` | `None` | the messages to stop, by the names the device's codec gives them (`VehicleSpeed` of a DBC, `scan` of a LiDAR); a list or one comma-separated string. `None` stops everything the device carries (camera frames, which have no name, included) |
| `direction` | `both` | `to_ecu` (what the bridge sends the ECU), `from_ecu` (what the ECU sends back), or `both` |
| `duration` | `None` | scenario seconds the action runs |
| `until` | `None` | a condition that ends the action |
| `entity_name` | `Ego` | the HILS ego |

The action runs from its trigger until `until` fires or `duration` has passed,
whichever comes first; with neither, until the scenario ends. Several actions
add up: a device stops what any running action names. While data is stopped,
the periodic messages are still encoded and only their frames are dropped, so
an E2E counter or a sequence number moves on as an ECU's would on a cut bus.
Stopping every one of an ECU's command messages (`from_ecu`) makes the run's
command go stale after `hils.stale_s`, and the ego brakes or holds it
(`hils.on_stale`). Stopping some of them does not: the command is merged from
every input message, so the fields of the stopped ones stay at their last
values while the others keep the command fresh.
The bridge carries everything again when the scenario ends, before its
`scenario_end` steps, so they reach the ECUs; a channel that fails to is
logged, the others are still carried again, and the next scenario's `start`
tries it again and fails with an error if it still stops data, rather than run
with it cut. A device the bridge
does not have ends the run with an error; on any ego but `ego.entity=hils` the
action only logs a warning, so one scenario serves HILS and simulation runs
alike.

### Virtual ECUs

An ECU can be simulated: its logic is an FMU (FMI 2.0 / 3.0), or a state chart
drawn in hilspy's studio, and hilspy runs several of them together on the
buses of a *system file* (its README, "Virtual ECUs"). The conditions and
actions in a chart are C from hilspy 0.22 on, which this package requires: a
chart written for an older one has to be
[changed](https://github.com/autowarefoundation/hilspy/pull/44). With `hils.config` the
run serves such a configuration **itself** -- no HILS PC and no
`scenario-hils`:

```bash
pip install 'autoware-carla-scenario[virtual-ecu]'   # brings a C compiler (Zig)
scenario ego.entity=hils hils.config=hils.yaml scenario=...
```

The ECUs advance with the run's ticks, each by the time it lasts, so
they take as long as the simulation says they do and act the same in every
run. The `virtual-ecu` extra is needed where charts, or FMUs that carry only
sources, are run and no C compiler is installed.

The package holds a complete example in `autoware_carla_scenario/hils/virtual_ecus`:
a driver assistance ECU (`ADAS`) asks a vehicle control ECU (`VCU`) for a speed
over a simulated CAN bus, and the VCU works the pedals. Its `hils.yaml`:

```yaml
clock: simulation
devices:
  ecus:
    url: ecu://system.json       # relative to this file
    messages:
      - name: VCU
        fields: {speed: $speed_kmh}
    inputs:
      - name: VCU
        command: {throttle: throttle, brake: brake}
lifecycle:
  scenario_start:
    - {send: ecus, name: VCU, fields: {ignition: true}}
    - {wait: ecus, name: VCU, fields: {state.On: Standby}, timeout: 2.0}
    - {send: ecus, name: ADAS, fields: {cruise: true, set_speed: 30.0}}
```

On an `ecu://` device **a message is an ECU and its fields are the ECU's
variables**: `messages` set its inputs from the ego's signals on every tick
(they take no `period`), `inputs` read the command from its variables, and a
`send` or `wait` step does either once. `state` is the active state of a chart,
`state.On` the one inside `On`. The codec is `json`, the default. An ECU or
variable `messages`, `inputs` or a `wait` name that is not there fails the run
at its start.

A scenario works the ECUs, and judges them, with an action and a condition
(cards *Send to ECU* and *ECU value* in the scenario editor):

```python
from autoware_carla_scenario import EcuSendAction, EcuValueCondition, ElapsedTimeCondition

# The ADAS ECU goes silent 5 s in; the VCU has to notice and stop the car.
self.register_pre_tick(
    EcuSendAction(
        "ADAS", {"silent": True}, condition=ElapsedTimeCondition(5.0, label="at_5s")
    )
)
self.register_pass_condition(
    EcuValueCondition("VCU", "state.On", "SafeStop", label="stops_safely")
)
```

Both take a `device` as well. Without one, the name is looked for among the
virtual ECUs; with one, they also serve a real ECU, on `scenario-hils` too: a
`dbc:` device's message is sent once, or its newest one of this scenario is
compared. On any ego but `ego.entity=hils` the action only logs a warning and
the condition never holds.

**Seeing what the ECUs did**: the log says every state transition
(`VCU: t=0.03 transition 2: Standby -> Drive [...]`), and the run records all
the ECUs did next to its other files, in `{Scenario}.ecus.jsonl`. Open it in
the studio with *Open log…* for the states and signals over time:

```bash
python -m hilspy.studio system.json
```

Notes:

- An FMU that fails ends its ECU: the error is logged, its command goes stale
  after `hils.stale_s` and the ego brakes or holds (`hils.on_stale`).
- [Communication loss](#communication-loss) on such a device names ECUs:
  `messages=["VCU"], direction="from_ecu"` keeps the VCU's command from the
  ego. The buses *between* the virtual ECUs are not cut; have an ECU stop
  sending instead (the example's `silent`).
- `ecu://` devices can sit beside others, and a system file's bus can be a real
  one (`can://can0`), in `hils.config` and under `scenario-hils` alike. Real
  ECUs live by the wall clock, so with one there `hils.config` holds the run to
  real time at most; under `scenario-hils`, which cannot, set
  `server.max_tick_rate_hz=20` (one over the tick's length), or a virtual ECU
  takes a real one for silent as the simulation outruns it. A simulation slower
  than real time makes the virtual ECUs' messages that much rarer for the real
  ones. `scenario-hils` also keeps the bus up between runs.
- `hils.config` needs `clock: simulation` and takes no `canvas:` (the run's own
  `canvas.config` renders the sensors); `carla`, `ego` and `runner` in the file
  are the run's own and are ignored. `startup` and `shutdown` steps run at each
  run's start and end.
- The signals are the ego's own ([Message devices](#message-devices)): there is
  none for the vehicle ahead.

### Time

With `clock: simulation` (the default) every device runs on simulated time: a
`hilspy.Clock` that the world's ticks advance by the simulated time that
passed. Periodic messages go out as the clock passes their periods and a
LiDAR revolution's packets as it reaches their times, so the ECU sees the
traffic the simulation implies even when CARLA runs slower or faster than
real time; the clock starts at the wall-clock time the bridge starts, so GNSS
time stamps are plausible. A LiDAR revolution is dated by when CARLA (or
carla_canvas) measured it, on that clock, not by when the bridge sends it: a
measurement that arrives ticks late (a renderer slower than the world's tick)
is sent late, but its packets carry the time it was measured at, as the ego's
state the other devices carry does.

How a revolution is dated depends on how hilspy's codec dates its rays. The
bridge does not go by the model's name -- hilspy reads one in any case, with
or without `-` and `_`, and by aliases, and a `profiles` file can define a
model under any name -- but by what the codec does: once, when it opens the
device, it sends the codec a ring of points all around and over many
elevations through memory, with the device's `rpm` (or `frame_rate`),
`profiles` and `angle_table`, and reads back when it dates each ray.

- A rotating model's codec dates each ray `azimuth / 360` of a revolution
  after the scan's time stamp, at the codec's `rpm` (the sensor's). A Hesai
  Pandar AT128, which keeps some 120 degrees of each revolution, dates it
  `(azimuth - z) / 360` of a revolution after, `z` the channel's: its 128
  channels fall into four groups of 32 that start at azimuths about 27.6,
  29.3, 30.6 and 32.4. The bridge starts each revolution where the codec
  does (azimuth 0; just before the earliest channel's start for a model
  that keeps part of the circle, as the AT128, or a `profiles` model whose
  field starts left of straight ahead; CARLA's LiDAR starts turning at
  -fov/2, and a narrower `horizontal_fov` that never looks at the codec's
  start is cut where its sweep jumps from the right edge back to the
  left), and dates it half a world tick after the sweep reached it:
  CARLA measures a tick's rays at its end, from a sweep through the tick, so
  with a 360-degree `horizontal_fov` each ray is dated within half a tick of
  the time it was measured, in the order CARLA measured them, and every
  revolution at least a period after the last, so that none is dated before
  the end of the one before.
- Not quite each ray for a model whose channels fire at azimuths of their
  own (Pandar40P, Pandar64, PandarQT64, PandarQT128, Pandar128E3X/E4X,
  PandarXT32M, VLP-32C, VLP-32MR, HDL-64E, VLS-128): the codec dates a ray
  by its channel's offset from the azimuth CARLA measured it at, which
  CARLA's LiDAR does not have, so the few rays within a channel's offset of
  azimuth 0 (some 0.3 to 3 percent of them, at 10 Hz) are dated in the
  other end of their revolution, most of a revolution off. No cut avoids it.
- A narrower `horizontal_fov` turns slower than the codec dates its rays,
  which it does at the 360-degree rate whatever the field (an AT128's
  too): half a tick still holds at up to two ticks a revolution, but at
  more the dates drift further from the ticks (some two and a half ticks at
  a 180-degree field, 10 Hz and 0.01 s ticks, more at narrower ones).
- Where the sweep starts over -- at the start, after a new episode, or after
  an arc of a whole revolution or more -- the rays swept before it next
  reaches the codec's zero make no whole revolution and are not sent: up to
  a revolution's. An arc of a whole revolution or more (a slow tick, lost
  measurements, carla_canvas skipping frames) is sent as it is, one
  revolution of rays CARLA measured at once, not cut at the codec's zero
  and dated as if its sweep ended when it was measured: the codec spreads
  its rays over the period before that by their azimuth from its zero,
  wherever the sweep crossed it, so rays measured together can be dated
  most of a revolution apart.
- A codec that dates its rays along a frame's scan pattern from its start
  instead (Seyond's Falcon-K1/K2, Robin-W, Robin-E1X and Hummingbird-D1,
  Cepton's Nova, Nova Ultra, Vista-X90/X90 Plus/X120 Plus and Vista Ultra,
  and a model a `profiles` file builds on one, whatever its name) starts
  each frame where CARLA's sweep does and dates it by when that sweep
  started, as is one the bridge could not probe (it says so, once). That is
  when the sweep's first ray that hit something was measured: a frame whose
  leading rays find nothing (sky) is dated that much late.

With `clock: wall` the devices run on real time: periodic messages from
hilspy's threads, sensor data sent from a thread per device as it arrives
(the newest data wins when a device falls behind). Use it when the
simulation runs in real time and the ECUs check timing against their own
clocks. A LiDAR revolution is then dated by when its arcs arrived, kept on the
sensor's period; a revolution without a single point (every ray dropped, or
only sky in view) has nothing to date it by and is not sent, and the next one
follows the period from the last revolution sent.

### Sensors rendered by carla_canvas

`canvas: canvas.yaml` has
[carla_canvas](https://github.com/autowarefoundation/carla_canvas) render the
bridge's cameras and LiDARs (3D Gaussian splatting, or any renderer behind its
gRPC protocol) instead of the CARLA server. The bridge points typesafe_carla's
sensor plugin at carla_canvas before anything listens, as `canvas.config`
does for a run (`autoware_carla_scenario.canvas.use_canvas`). Its `sensors`
rules can select the bridge's sensors by `role_name`, which is the device's
name. Keep carla_canvas's asynchronous rendering (`renderer.async`, its
default): the bridge does not tick the world, and the asynchronous path renders
each frame the runner ticks. carla_canvas's client is installed with
`--with 'carla-canvas[client]>=0.2'`.

carla_canvas renders a frame at a time, every sensor of it in turn, and the
ticks that come while it renders are not rendered: when rendering a frame takes
longer than a tick, the sensors measure less often (a camera's frame rate is
one over the rendering time) and reach the ECUs that much later. So:

- Tick in real time (`server.max_tick_rate_hz=20` at the 0.05 s step) and keep
  a frame's rendering, all the bridge's sensors together, under a tick.
- Run the renderer resident on the HILS PC's GPU (`carla-canvas serve`, say as
  a systemd unit) rather than started by the bridge: the first `listen()` of a
  scenario connects to it and has it load the world (each scenario, with
  `world_reset=reload`), which counts against `hils.ready_timeout_s`; raise it
  to cover that. The periodic messages keep flowing meanwhile.
- Give the bridge a renderer of its own (its own `renderer.endpoint`): a run
  that renders its own sensors with `canvas.config` uses another one.
- A camera's frames over another host's network are large (1280x720 BGRA at
  20 Hz is some 590 Mbit/s): keep the renderer on the HILS PC.

## Limitations

- One run at a time: a second run that connects while one is served waits for
  it (and fails its own `hils.connect_timeout_s` meanwhile).
- One ego. Run one `scenario-hils` per ego role (and `runner.listen` port) for
  more, and set the PC up for all of them with one `--setup` naming every
  configuration ([Setting up the HILS PC](#setting-up-the-hils-pc)): hilspy's
  playbooks replace the PC's whole set of vcan interfaces and v4l2loopback
  devices, so `--setup` for one bridge alone removes the others' devices.
- Sensors are the ray-cast LiDAR and the cameras; GNSS and IMU are signals of
  the ego's state, without CARLA's sensor noise.
- A sensor's data reaches the devices on the tick after the one it was
  measured on when it arrives after that tick; an ECU command reaches the ego
  on the run's next tick after it arrives, and its age (`hils.stale_s`) is
  counted from then.
