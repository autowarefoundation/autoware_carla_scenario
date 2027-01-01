"""The T4 dataset's ROS 2 bag in MCAP (``t4.mcap``): written beside the
dataset's samples, on the fake world of test_t4_dataset.py, and read back with
mcap-ros2-support's reader -- the key frames, the ego, the sweeps, the camera
frames and the boxes the dataset holds -- and with t4-devkit's sanity checker,
which then finds the dataset's bag (no STR005)."""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from autoware_carla_scenario import t4, t4_bag
from autoware_carla_scenario.t4 import T4Settings, T4UnavailableError

from .test_t4_dataset import (
    OFFSETS,
    _ActorSnapshot,
    _driver,
    _jpeg,
    _no_driver_sensors_offered,  # noqa: F401 - an autouse fixture
    _record,
    _start,
    _sweeps,
    _table,
    _World,
    _xyz,
)

pytest.importorskip("autoware_carla_scenario_t4")
pytest.importorskip("mcap_ros2")

MCAP = {"mcap": True}


def _bag(root: Path) -> Path:
    return root / "0" / t4_bag.BAG_DIRECTORY


def _messages(root: Path) -> dict[str, list[Any]]:
    """Every message of the dataset's bag, decoded, by topic, oldest first."""
    from mcap.reader import make_reader  # noqa: PLC0415
    from mcap_ros2.decoder import DecoderFactory  # noqa: PLC0415

    (path,) = _bag(root).glob("*.mcap")
    by_topic: dict[str, list[Any]] = defaultdict(list)
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, message, ros_msg in reader.iter_decoded_messages(
            log_time_order=True
        ):
            by_topic[channel.topic].append(
                SimpleNamespace(log_time_ns=message.log_time, ros_msg=ros_msg)
            )
    return dict(by_topic)


def _stamp_ns(header: Any) -> int:
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def _message_stamp(message: Any) -> int:
    """A message's header stamp: a TF or marker array's first item's."""
    for items in ("transforms",):
        if hasattr(message, items):
            return _stamp_ns(getattr(message, items)[0].header)
    return _stamp_ns(message.header)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_the_bag_is_off_by_default_and_asked_for_with_t4_mcap() -> None:
    assert T4Settings.from_driver(_driver(), {}).mcap is False
    assert T4Settings.from_driver(_driver(), {"mcap": None}).mcap is False
    assert T4Settings.from_driver(_driver(), MCAP).mcap is True


@pytest.mark.parametrize("value", ["ture", 2, 0.0])
def test_t4_mcap_must_be_a_switch(value: Any) -> None:
    """``bool("ture")`` would be truthy: only true or false, or a spelling
    of either (config_flags.check_flag, #4580), says it."""
    with pytest.raises(ValueError, match="t4.mcap must be true or false"):
        T4Settings.from_driver(_driver(), {"mcap": value})


def test_a_run_refuses_a_bag_without_mcap(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoware_carla_scenario.examples import run  # noqa: PLC0415

    real = t4_bag.importlib.import_module

    def missing(name: str) -> Any:
        if name.startswith("mcap"):
            raise ImportError(name)
        return real(name)

    monkeypatch.setattr(t4_bag.importlib, "import_module", missing)
    without = OmegaConf.create({"t4": {"enabled": True}, "driver": {}})
    assert run.build_t4_recorder(without) is not None
    with_bag = OmegaConf.create({"t4": {"enabled": True, "mcap": True}, "driver": {}})
    with pytest.raises(
        T4UnavailableError, match=r"t4\.mcap.*autoware-carla-scenario\[t4\]"
    ):
        run.build_t4_recorder(with_bag)


# ---------------------------------------------------------------------------
# The bag
# ---------------------------------------------------------------------------


def test_no_bag_unless_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch)
    assert not _bag(root).exists()


def test_the_bag_holds_every_key_frame_on_its_topics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    messages = _messages(root)
    assert {topic: len(m) for topic, m in messages.items()} == {
        t4_bag.TF_STATIC_TOPIC: 1,
        t4_bag.TF_TOPIC: 5,
        t4_bag.KINEMATIC_STATE_TOPIC: 5,
        t4_bag.LIDAR_TOPIC: 5,
        "/sensing/camera/cam_front/image_raw/compressed": 5,
        "/sensing/camera/cam_front/camera_info": 5,
        t4_bag.OBJECTS_TOPIC: 5,
    }
    # The samples' times, in nanoseconds, on every topic.
    stamps = [1000 * s["timestamp"] for s in _table(root, "sample")]
    for topic, items in messages.items():
        if topic != t4_bag.TF_STATIC_TOPIC:
            assert [m.log_time_ns for m in items] == stamps, topic
            assert [_message_stamp(m.ros_msg) for m in items] == stamps, topic

    metadata = yaml.safe_load((_bag(root) / "metadata.yaml").read_text())
    info = metadata["rosbag2_bagfile_information"]
    assert info["storage_identifier"] == "mcap"
    assert info["relative_file_paths"] == ["CutInScenario_0.mcap"]
    assert info["message_count"] == 31
    assert info["starting_time"]["nanoseconds_since_epoch"] == stamps[0]
    assert info["duration"]["nanoseconds"] == stamps[-1] - stamps[0]
    counts = {
        t["topic_metadata"]["name"]: t["message_count"]
        for t in info["topics_with_message_count"]
    }
    assert counts == {topic: len(m) for topic, m in messages.items()}


def test_the_bags_ego_is_the_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    messages = _messages(root)
    for pose, odometry, tf in zip(
        _table(root, "ego_pose"),
        messages[t4_bag.KINEMATIC_STATE_TOPIC],
        messages[t4_bag.TF_TOPIC],
    ):
        odom = odometry.ros_msg
        assert (odom.header.frame_id, odom.child_frame_id) == ("map", "base_link")
        p, q = odom.pose.pose.position, odom.pose.pose.orientation
        np.testing.assert_allclose([p.x, p.y, p.z], pose["translation"], atol=1e-6)
        np.testing.assert_allclose([q.w, q.x, q.y, q.z], pose["rotation"], atol=1e-9)
        linear, angular = odom.twist.twist.linear, odom.twist.twist.angular
        np.testing.assert_allclose(
            [linear.x, linear.y, linear.z], pose["twist"][:3], atol=1e-9
        )
        # T4's angular part is (yaw_rate, pitch_rate, roll_rate); a ROS
        # Vector3 is (roll, pitch, yaw) about (x, y, z).
        yaw_rate, pitch_rate, roll_rate = pose["twist"][3:6]
        np.testing.assert_allclose(
            [angular.x, angular.y, angular.z],
            [roll_rate, pitch_rate, yaw_rate],
            atol=1e-9,
        )
        (transform,) = tf.ros_msg.transforms
        t = transform.transform.translation
        np.testing.assert_allclose([t.x, t.y, t.z], pose["translation"], atol=1e-6)


class _TurningWorld(_World):
    """The fake world's ego turning right at 30 deg/s, rolling at 10 deg/s and
    pitching at 20 deg/s (CARLA's left-handed axes)."""

    def get_snapshot(self) -> Any:
        snapshot = super().get_snapshot()
        ego = snapshot[0]
        assert ego.id == 1
        snapshot[0] = _TurningEgo(ego.id, ego.get_transform(), ego.get_velocity())
        return snapshot


class _TurningEgo(_ActorSnapshot):
    def get_angular_velocity(self) -> Any:
        return _xyz(10.0, 20.0, 30.0)


def test_the_bags_turning_ego_has_its_yaw_rate_in_angular_z(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch, section=MCAP, world=_TurningWorld())
    odometries = _messages(root)[t4_bag.KINEMATIC_STATE_TOPIC]
    assert odometries
    for odometry in odometries:
        angular = odometry.ros_msg.twist.twist.angular
        # Right-handed base_link: a right turn is a negative yaw rate about z,
        # and CARLA's roll flips sign while its pitch does not.
        np.testing.assert_allclose(
            [angular.x, angular.y, angular.z],
            np.radians([-10.0, 20.0, -30.0]),
            atol=1e-9,
        )


def test_the_bags_cloud_is_the_datasets_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    clouds = _messages(root)[t4_bag.LIDAR_TOPIC]
    for message, sweep in zip(clouds, _sweeps(root)):
        cloud = message.ros_msg
        assert cloud.header.frame_id == "base_link"
        assert [f.name for f in cloud.fields] == ["x", "y", "z", "intensity"]
        # The sweep's file as it is: the ring after the four fields is padding.
        assert cloud.point_step == 20 and cloud.width == len(sweep)
        points = np.frombuffer(bytes(cloud.data), dtype="<f4").reshape(-1, 5)
        np.testing.assert_array_equal(points, sweep)


def test_the_bags_objects_are_the_datasets_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    annotations = _table(root, "sample_annotation")
    (instance,) = _table(root, "instance")
    arrays = _messages(root)[t4_bag.OBJECTS_TOPIC]
    assert len(arrays) == len(annotations) == 5
    for array, annotation in zip(arrays, annotations):
        assert array.ros_msg.header.frame_id == "map"
        (tracked,) = array.ros_msg.objects  # the pedestrian 500 m away is not
        # One instance, one object id: its token's bytes.
        assert bytes(tracked.object_id.uuid) == bytes.fromhex(instance["token"])
        (classification,) = tracked.classification
        assert (classification.label, classification.probability) == (1, 1.0)  # CAR
        kinematics = tracked.kinematics
        pose = kinematics.pose_with_covariance.pose
        p, q = pose.position, pose.orientation
        np.testing.assert_allclose(
            [p.x, p.y, p.z], annotation["translation"], atol=1e-9
        )
        np.testing.assert_allclose(
            [q.w, q.x, q.y, q.z], annotation["rotation"], atol=1e-9
        )
        assert kinematics.orientation_availability == 2  # AVAILABLE
        # The car drives along its own x: 10 m/s forward in its own frame.
        twist = kinematics.twist_with_covariance.twist.linear
        np.testing.assert_allclose([twist.x, twist.y, twist.z], [10.0, 0, 0], atol=1e-9)
        width, length, height = annotation["size"]
        dimensions = tracked.shape.dimensions
        assert tracked.shape.type == 0  # BOUNDING_BOX
        np.testing.assert_allclose(
            [dimensions.x, dimensions.y, dimensions.z], [length, width, height]
        )
    assert (
        OFFSETS[0]
        < arrays[0].ros_msg.objects[0].kinematics.pose_with_covariance.pose.position.x
    )


def test_the_bags_cameras_are_the_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    messages = _messages(root)
    (static,) = messages[t4_bag.TF_STATIC_TOPIC]
    (mount,) = static.ros_msg.transforms
    assert (mount.header.frame_id, mount.child_frame_id) == (
        "base_link",
        "cam_front/camera_optical_link",
    )
    sensors = {s["token"]: s["channel"] for s in _table(root, "sensor")}
    (calibrated,) = [
        c
        for c in _table(root, "calibrated_sensor")
        if sensors[c["sensor_token"]] == "CAM_FRONT"
    ]
    t, r = mount.transform.translation, mount.transform.rotation
    np.testing.assert_allclose([t.x, t.y, t.z], calibrated["translation"], atol=1e-9)
    np.testing.assert_allclose([r.w, r.x, r.y, r.z], calibrated["rotation"], atol=1e-9)

    info = messages["/sensing/camera/cam_front/camera_info"][0].ros_msg
    assert (info.width, info.height, info.distortion_model) == (64, 48, "plumb_bob")
    np.testing.assert_allclose(
        np.reshape(info.k, (3, 3)), calibrated["camera_intrinsic"]
    )
    np.testing.assert_allclose(info.d, calibrated["camera_distortion"])
    for message in messages["/sensing/camera/cam_front/image_raw/compressed"]:
        image = message.ros_msg
        assert image.format == "jpeg"
        assert image.header.frame_id == "cam_front/camera_optical_link"
        assert bytes(image.data)[:2] == b"\xff\xd8"


def test_a_driver_policys_frames_go_into_the_bag_as_fed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world, section=MCAP)
    finally:
        t4.withdraw_driver_sensors()
    jpeg = _jpeg()
    for frame in range(101, 111):
        world.frame = frame
        if frame % 2 == 1:
            recording.feed_lidar(
                frame, np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32)
            )
            recording.feed_camera_jpeg(frame, "cam_front", jpeg)
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    messages = _messages(root)
    images = messages["/sensing/camera/cam_front/image_raw/compressed"]
    assert [bytes(m.ros_msg.data) for m in images] == [jpeg] * 5
    points = np.frombuffer(
        bytes(messages[t4_bag.LIDAR_TOPIC][0].ros_msg.data), dtype="<f4"
    )
    # On T4's intensity scale, as the dataset's sweep, its ring -1.
    np.testing.assert_allclose(points, [11.25, -3.5, 0.7, 0.9 * 255.0, -1.0], rtol=1e-6)


def test_a_failing_bag_leaves_the_dataset_and_no_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(bag: Any, root: Path) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(t4_bag, "_write_samples", broken)
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    assert len(_table(root, "sample")) == 5
    assert not _bag(root).exists()


def test_a_bag_is_written_from_any_finished_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_bag reads the dataset's tables and files alone: a dataset written
    without a bag can be given one afterwards, the same bag."""
    root, _ = _record(tmp_path, monkeypatch)
    assert not _bag(root).exists()
    assert t4_bag.write_bag(root / "0", "CutInScenario") == _bag(root)
    assert len(_messages(root)[t4_bag.TF_TOPIC]) == 5


def _write_table(root: Path, name: str, rows: list[dict[str, Any]]) -> None:
    (root / "0" / "annotation" / f"{name}.json").write_text(json.dumps(rows))


def test_a_recorded_datasets_bag_holds_its_key_frames_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recorded T4 dataset's non-key sweeps and camera frames carry their
    sample's token too: they are not written, and the ego is the key frame's,
    even with a non-key row first (#3928)."""
    root, _ = _record(tmp_path, monkeypatch)
    key_rows = _table(root, "sample_data")
    key_sweeps = _sweeps(root)
    poses = _table(root, "ego_pose")
    pose_by_token = {p["token"]: p for p in poses}
    non_key: list[dict[str, Any]] = []
    for row in key_rows:
        for later_us in (50_000, 100_000):
            pose = dict(pose_by_token[row["ego_pose_token"]], token=uuid.uuid4().hex)
            pose["translation"] = [v + 100.0 for v in pose["translation"]]
            poses.append(pose)
            other = dict(
                row,
                token=uuid.uuid4().hex,
                ego_pose_token=pose["token"],
                timestamp=row["timestamp"] + later_us,
                is_key_frame=False,
            )
            if row["fileformat"] != "jpg":
                # A sweep of its own, so a non-key cloud would show.
                other["filename"] = row["filename"].replace(".pcd.bin", "_nk.pcd.bin")
                np.zeros((3, 5), dtype=np.float32).tofile(
                    root / "0" / other["filename"]
                )
            non_key.append(other)
    # A key row without is_key_frame is still a key frame.
    for row in key_rows[:2]:
        del row["is_key_frame"]
    _write_table(root, "ego_pose", poses)
    _write_table(root, "sample_data", non_key + key_rows)

    assert t4_bag.write_bag(root / "0", "Run") == _bag(root)
    messages = _messages(root)
    assert {topic: len(m) for topic, m in messages.items()} == {
        t4_bag.TF_STATIC_TOPIC: 1,
        t4_bag.TF_TOPIC: 5,
        t4_bag.KINEMATIC_STATE_TOPIC: 5,
        t4_bag.LIDAR_TOPIC: 5,
        "/sensing/camera/cam_front/image_raw/compressed": 5,
        "/sensing/camera/cam_front/camera_info": 5,
        t4_bag.OBJECTS_TOPIC: 5,
    }
    stamps = [1000 * s["timestamp"] for s in _table(root, "sample")]
    for topic, items in messages.items():
        if topic != t4_bag.TF_STATIC_TOPIC:
            assert [m.log_time_ns for m in items] == stamps, topic
    for message, sweep in zip(messages[t4_bag.LIDAR_TOPIC], key_sweeps):
        points = np.frombuffer(bytes(message.ros_msg.data), dtype="<f4")
        np.testing.assert_array_equal(points.reshape(-1, 5), sweep)
    key_poses = [
        p for p in poses if p["token"] in {r["ego_pose_token"] for r in key_rows}
    ]
    for pose, odometry in zip(key_poses, messages[t4_bag.KINEMATIC_STATE_TOPIC]):
        p = odometry.ros_msg.pose.pose.position
        np.testing.assert_allclose([p.x, p.y, p.z], pose["translation"], atol=1e-6)


def test_a_recorded_datasets_dotted_categories_get_their_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``vehicle.car`` is a CAR, not UNKNOWN (#3928)."""
    root, _ = _record(tmp_path, monkeypatch)
    categories = _table(root, "category")
    for category in categories:
        assert category["name"] == "car"
        category["name"] = "vehicle.car"
    _write_table(root, "category", categories)
    assert t4_bag.write_bag(root / "0", "Run") == _bag(root)
    arrays = _messages(root)[t4_bag.OBJECTS_TOPIC]
    assert len(arrays) == 5
    for array in arrays:
        (tracked,) = array.ros_msg.objects
        assert [c.label for c in tracked.classification] == [1]  # CAR


@pytest.mark.parametrize(
    ("name", "label"),
    [
        # The framework's own categories, and every exact name: as they were.
        ("car", 1),
        ("truck", 2),
        ("bus", 3),
        ("trailer", 4),
        ("motorcycle", 5),
        ("bicycle", 6),
        ("pedestrian", 7),
        ("animal", 8),
        # A recorded dataset's dotted ones (#3928).
        ("vehicle.car", 1),
        ("vehicle.emergency (ambulance & police)", 1),
        ("vehicle.truck", 2),
        ("vehicle.bus (bendy & rigid)", 3),
        ("vehicle.trailer", 4),
        ("vehicle.motorcycle", 5),
        ("vehicle.bicycle", 6),
        ("pedestrian.adult", 7),
        ("pedestrian.construction_worker", 7),
        ("static_object.animal", 8),
        ("movable_object.barrier", 0),
        ("", 0),
    ],
)
def test_a_category_is_classified_by_its_words(name: str, label: int) -> None:
    assert t4_bag._label(name) == label


def _snapshot(directory: Path) -> dict[str, bytes]:
    """Every file in *directory* (scratch files too) and its bytes."""
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def _without_mcap(monkeypatch: pytest.MonkeyPatch) -> None:
    """As on a machine without the ``t4`` extra: no ``mcap*`` module."""
    real = t4_bag.importlib.import_module

    def missing(name: str) -> Any:
        if name.startswith("mcap"):
            raise ImportError(name)
        return real(name)

    monkeypatch.setattr(t4_bag.importlib, "import_module", missing)


def test_a_rerun_without_the_modules_keeps_the_earlier_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure before anything is written leaves the earlier bag and its
    metadata.yaml as they were (#3927)."""
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    before = _snapshot(_bag(root))
    assert sorted(before) == ["CutInScenario_0.mcap", "metadata.yaml"]
    _without_mcap(monkeypatch)
    assert t4_bag.write_bag(root / "0", "CutInScenario") is None
    assert _snapshot(_bag(root)) == before


def test_a_rerun_failing_mid_write_keeps_the_earlier_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame file gone: the new bag fails half written, and only its scratch
    file is removed (#3927)."""
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    before = _snapshot(_bag(root))
    camera = [
        item
        for item in _table(root, "sample_data")
        if str(item["filename"]).endswith(".jpg")
    ][-1]
    (root / "0" / camera["filename"]).unlink()
    assert t4_bag.write_bag(root / "0", "CutInScenario") is None
    assert _snapshot(_bag(root)) == before


def test_a_first_bag_failing_mid_write_leaves_no_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch)
    sweep = [
        item
        for item in _table(root, "sample_data")
        if str(item["filename"]).endswith(".pcd.bin")
    ][-1]
    (root / "0" / sweep["filename"]).unlink()
    assert t4_bag.write_bag(root / "0", "CutInScenario") is None
    assert not _bag(root).exists()


def test_a_rerun_from_a_dataset_without_samples_keeps_the_earlier_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing to replace the earlier bag with: it stays, metadata and all."""
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    before = _snapshot(_bag(root))
    (root / "0" / "annotation" / "sample.json").write_text("[]")
    assert t4_bag.write_bag(root / "0", "CutInScenario") is None
    assert _snapshot(_bag(root)) == before


def test_a_rerun_replaces_the_earlier_bag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that succeeds still replaces the bag and its metadata.yaml,
    leaving no scratch file."""
    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    (_bag(root) / "CutInScenario_0.mcap").write_bytes(b"stale")
    (_bag(root) / "metadata.yaml").write_text("stale: true\n")
    assert t4_bag.write_bag(root / "0", "CutInScenario") == _bag(root)
    assert sorted(_snapshot(_bag(root))) == ["CutInScenario_0.mcap", "metadata.yaml"]
    assert len(_messages(root)[t4_bag.TF_TOPIC]) == 5
    metadata = yaml.safe_load((_bag(root) / "metadata.yaml").read_text())
    info = metadata["rosbag2_bagfile_information"]
    assert info["relative_file_paths"] == ["CutInScenario_0.mcap"]
    assert info["message_count"] == 31


def test_a_dataset_without_samples_gets_no_bag(tmp_path: Path) -> None:
    (tmp_path / "annotation").mkdir()
    (tmp_path / "annotation" / "sample.json").write_text("[]")
    assert t4_bag.write_bag(tmp_path, "Empty") is None
    assert not (tmp_path / t4_bag.BAG_DIRECTORY).exists()


def test_a_dataset_with_its_bag_passes_t4_devkits_sanity_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("t4_devkit")
    from t4_devkit.sanity import sanity_check  # noqa: PLC0415

    root, _ = _record(tmp_path, monkeypatch, section=MCAP)
    result = sanity_check(str(root))
    assert result.is_passed()
    warnings = {r.id for r in result.reports if r.status.name == "FAILED"}
    # The bag is found; only the point cloud map is still missing.
    assert warnings <= {"STR009"}
