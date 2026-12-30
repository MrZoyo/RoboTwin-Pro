"""CPU checks for the X16 setup helper as shipped in the patch bundle, without SAPIEN."""

import importlib.util
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robotwin_pro import patchset

np = pytest.importorskip("numpy")

SCALE = [-0.01, 0.045]
LIMITS = [[0.0, 0.04765], [0.0, 0.04765]]


@pytest.fixture(scope="module")
def physical(tmp_path_factory):
    work = tmp_path_factory.mktemp("robot_init")
    path = "envs/_mp_robot_init.py"
    patches = patchset.load_bundle()["manifest"]["patches"]
    (patch,) = [p for p in patches if p["fix_ids"] == ["X16-plus-robot-physical"]]
    subprocess.run(
        ["git", "apply", f"--include={path}", str(patchset.BUNDLE / patch["file"])], cwd=work, check=True
    )
    spec = importlib.util.spec_from_file_location("mp_robot_init_under_test", work / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("requested, meters", [(0.05, 0.00225), (0.95, 0.04275), (1.0, 0.045)])
def test_opening_uses_physical_travel(physical, requested, meters):
    command = physical.opening(requested, SCALE, LIMITS)
    assert 0 <= command <= 1
    # The controller applies this affine map. Sending 0.05 directly would target -7.25 mm.
    assert SCALE[0] + command * (SCALE[1] - SCALE[0]) == pytest.approx(meters)


def test_opening_intersects_both_finger_limits(physical):
    limits = [[0.003, 0.04765], [0, 0.041]]
    command = physical.opening(0.5, SCALE, limits)
    assert SCALE[0] + command * (SCALE[1] - SCALE[0]) == pytest.approx(0.022)


@pytest.mark.parametrize(
    "fraction, limits",
    [(-0.1, LIMITS), (1.1, LIMITS), (np.nan, LIMITS), (0.5, [[0.03, 0.04], [0, 0.02]])],
)
def test_invalid_travel_is_rejected(physical, fraction, limits):
    with pytest.raises(ValueError):
        physical.opening(fraction, SCALE, limits)


def contact(first, second, *impulses, separation=0.01):
    return SimpleNamespace(
        bodies=[SimpleNamespace(entity=SimpleNamespace(name=name)) for name in (first, second)],
        points=[SimpleNamespace(impulse=np.array(vector), separation=separation) for vector in impulses],
    )


@pytest.fixture
def robot():
    def finger(drive):
        joint = SimpleNamespace(get_limits=lambda: [LIMITS[0]], get_drive_target=lambda: [drive])
        return joint, 1.0, 0.0

    left = [finger(0.00225), finger(0.00225)]
    right = [finger(0.04275), finger(0.04275)]
    # One articulation with interleaved joints. The arm getters append the cached gripper command,
    # even in the "real" getter. The helper must read both physical fingers from qpos instead.
    entity = SimpleNamespace(
        get_active_joints=lambda: [right[1][0], left[0][0], right[0][0], left[1][0]],
        get_qpos=lambda: np.array([0.042, 0.002, 0.043, 0.003]),
    )
    return SimpleNamespace(
        is_dual_arm=True,
        left_arm_joints_name=[f"fl_joint{i}" for i in range(1, 7)],
        right_arm_joints_name=[f"fr_joint{i}" for i in range(1, 7)],
        left_entity=entity,
        right_entity=entity,
        left_gripper=left,
        right_gripper=right,
        left_gripper_scale=SCALE,
        right_gripper_scale=SCALE,
        get_normal_real_gripper_val=lambda: [0.3, 0.8],
        get_left_arm_jointState=lambda: [0.1] * 6 + [0.3],
        get_right_arm_jointState=lambda: [-0.1] * 6 + [0.8],
        get_left_arm_real_jointState=lambda: [0.095] * 6 + [0.3],
        get_right_arm_real_jointState=lambda: [-0.095] * 6 + [0.8],
    )


def test_commands_start_at_current_drive(physical, robot):
    robot.left_gripper_val = robot.right_gripper_val = 0
    expected = [(0.01 + travel) / 0.055 for travel in (0.00225, 0.04275)]
    assert physical.commands(robot, [0.05, 0.95]) == pytest.approx(expected)
    assert (robot.left_gripper_val, robot.right_gripper_val) == (0.3, 0.8)
    robot.right_gripper[1] = (robot.right_gripper[1][0], -1, 0)
    with pytest.raises(ValueError):
        physical.commands(robot, [0.05, 0.95])


def test_snapshot_separates_measured_state_drives_and_commands(physical, robot):
    state = physical.snapshot(robot, SimpleNamespace(get_contacts=lambda: []))
    assert state["target"] == [0.1] * 6 + [0.3] + [-0.1] * 6 + [0.8]
    assert state["fingers"] == [0.002, 0.003, 0.043, 0.042]
    assert state["drives"] == [0.00225] * 2 + [0.04275] * 2
    assert state["real"] == pytest.approx([0.095] * 6 + [0.0125 / 0.055] + [-0.095] * 6 + [0.0525 / 0.055])
    robot.left_entity.get_qpos = lambda: [0.042, np.nan, 0.043, 0.003]
    with pytest.raises(ValueError):
        physical.snapshot(robot, SimpleNamespace(get_contacts=lambda: []))


def test_contact_detection_and_elbow_selection(physical, robot):
    contacts = [
        contact("table", "box", [1, 0, 0]),
        contact("fr_link2", "fr_link4", [1e-6, 0, 0]),
        contact("fl_link5", "fl_link2", [0, 0, 0], [8e-7, 0, 8e-7]),
        contact("fr_link2", "fl_link4", [0, 1, 0]),
        contact("table", "fr_link4", [0, -1, 0]),
    ]
    scene = SimpleNamespace(get_contacts=lambda: contacts)
    state = physical.snapshot(robot, scene)
    assert state["contacts"] == [["fl_link2", "fl_link5"], ["fl_link4", "fr_link2"], ["fr_link4", "table"]]
    assert physical.corrections(state) == ["left"]
    contacts.append(contact("fr_link4", "fr_link2", [0, 0, 0.01]))
    assert physical.corrections(physical.snapshot(robot, scene)) == ["left", "right"]
    contacts.append(contact("fr_link2", "fr_link5", [0, np.nan, 0]))
    with pytest.raises(ValueError):
        physical.snapshot(robot, scene)


def test_near_pairs_are_distinct_from_active_impulses(physical, robot):
    contacts = [
        contact("fl_link2", "fl_base_link", [0, 0, 0], separation=0.0005),
        contact("fr_link4", "fr_link2", [0, 0, 0], separation=-0.0001),
        contact("fr_link2", "fr_base_link", [0, 0, 0], separation=0.000501),
    ]
    state = physical.snapshot(robot, SimpleNamespace(get_contacts=lambda: contacts))
    assert state["contacts"] == []
    assert state["near"] == [["fl_base_link", "fl_link2"], ["fr_link2", "fr_link4"]]
    state["target"][1], state["target"][8] = -0.19, -0.225
    assert physical.shoulders(state) == ["right"]
    assert physical.corrections(state) == ["right"]


@pytest.mark.parametrize(
    "elbows, shoulders",
    [
        ([], []),
        (["left"], []),
        ([], ["right"]),
        (["right"], ["left"]),
        (["left", "right"], ["left", "right"]),
    ],
)
def test_prepare_moves_only_affected_joints(physical, robot, elbows, shoulders):
    requested = [0.05, 0.95]
    applied = physical.commands(robot, requested)
    left = [0.1, -0.21 if "left" in shoulders else -0.1, -0.02, 0.04, -0.01, 0.06, applied[0]]
    right = [-0.1, -0.225 if "right" in shoulders else -0.1, -0.18, 0.04, 0.12, -0.09, applied[1]]
    robot.get_left_arm_jointState = robot.get_left_arm_real_jointState = lambda: left
    robot.get_right_arm_jointState = robot.get_right_arm_real_jointState = lambda: right
    affected = set(elbows + shoulders)

    def set_arm(q, velocity, side):
        assert velocity == [0] * 6 and side in affected
        arm = left if side == "left" else right
        arm[:6] = q

    robot.set_arm_joints = Mock(side_effect=set_arm)
    pairs = {"left": ("fl_link2", "fl_link4"), "right": ("fr_link2", "fr_link5")}
    hits = [contact(*pairs[side], [0.01, 0, 0]) for side in elbows]
    for side in shoulders:
        prefix = "fl" if side == "left" else "fr"
        hits.append(contact(prefix + "_base_link", prefix + "_link2", [0.01, 0, 0]))
    step = Mock()
    scene = SimpleNamespace(get_contacts=lambda: hits if step.call_count == 500 else [], step=step)
    before = np.random.get_state()
    result = physical.prepare(SimpleNamespace(robot=robot, scene=scene), requested, applied)
    np.testing.assert_equal(np.random.get_state(), before)
    assert result["corrected"] == elbows and result["shoulders"] == shoulders
    assert robot.set_arm_joints.call_count == len(affected)
    assert scene.step.call_count == (1000 if affected else 500)
    expected = result["raw"]["target"].copy()
    assert expected[1:3] == [-0.21 if "left" in shoulders else -0.1, -0.02]
    assert expected[8:10] == [-0.225 if "right" in shoulders else -0.1, -0.18]
    for side, index, angle in (("left", 1, 0.05), ("right", 8, 0.18)):
        if side in shoulders:
            expected[index] = -0.19
        if side in elbows:
            expected[index + 1] = angle
    assert result["ready"]["target"] == expected


@pytest.mark.parametrize(
    "field, index, error",
    [
        ("real", 9, 0.0101),
        ("target", 6, 2e-6),
        ("drives", 1, 2e-6),
        ("fingers", 3, 0.0011),
        ("contacts", None, ["fr_link4", "table"]),
    ],
)
def test_check_rejects_bad_starts(physical, robot, field, index, error):
    requested = [0.05, 0.95]
    applied = physical.commands(robot, requested)
    state = physical.snapshot(robot, SimpleNamespace(get_contacts=lambda: []))
    state["target"][6], state["target"][13] = applied
    state["real"] = state["target"].copy()
    state["fingers"] = state["drives"].copy()
    physical.check(state, applied, requested)
    if field == "contacts":
        state[field].append(error)
    else:
        state[field][index] += error
    with pytest.raises(RuntimeError):
        physical.check(state, applied, requested)
