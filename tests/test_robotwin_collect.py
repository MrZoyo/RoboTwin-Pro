"""Pure-Python checks of native/collect.py; nothing here imports RoboTwin, sapien or torch."""

import ast
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "src/robotwin_pro/native/collect.py"


def load():
    spec = importlib.util.spec_from_file_location("robotwin_collect_under_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = load()

try:
    import numpy as np
except ImportError:  # the array helpers need NumPy; the bookkeeping tests below do not
    np = None

try:
    import h5py
except ImportError:
    h5py = None

needs_numpy = unittest.skipIf(np is None, "NumPy is not installed in this interpreter")


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = fn(*a, **k)
    return rc, out.getvalue()


class ImportSurface(unittest.TestCase):
    def test_top_level_imports_are_standard_library(self):
        tree = ast.parse(PATH.read_text())
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or "").split(".")[0])
        stdlib = getattr(sys, "stdlib_module_names", None)
        self.assertFalse(names & {"numpy", "h5py", "sapien", "torch", "cv2", "PIL", "envs", "robotwin_pro"})
        if stdlib:
            self.assertTrue(names <= set(stdlib), names - set(stdlib))


@needs_numpy
class Depth(unittest.TestCase):
    def position(self, z):
        z = np.asarray(z, dtype=np.float32)
        p = np.zeros(z.shape + (4,), dtype=np.float32)
        p[..., 2] = z
        return p

    def test_values_rounding_and_invalid(self):
        z = [[-0.5, -1.0004, -1.0006, np.nan], [np.inf, 0.2, -70.0, -0.0004]]
        pos = self.position(z)
        before = pos.copy()
        alpha = np.full((2, 4), 255, np.uint8)
        d, valid = C.depth_mm_u16(pos, alpha)
        self.assertEqual(d.dtype, np.uint16)
        self.assertEqual(d.tolist(), [[500, 1000, 1001, 0], [0, 0, 0, 0]])
        self.assertEqual(valid.tolist(), [[True, True, True, False], [False, False, False, False]])
        np.testing.assert_array_equal(pos, before)  # the input is not modified

    def test_alpha_zero_is_invalid(self):
        pos = self.position([[-1.0, -2.0]])
        d, valid = C.depth_mm_u16(pos, np.array([[0, 7]], np.uint8))
        self.assertEqual(d.tolist(), [[0, 2000]])
        self.assertEqual(valid.tolist(), [[False, True]])

    def test_upper_bound(self):
        d, _ = C.depth_mm_u16(self.position([[-65.535, -65.5356]]), None)
        self.assertEqual(d.tolist(), [[65535, 0]])

    def test_bad_shapes(self):
        with self.assertRaises(C.SelfCheckError):
            C.depth_mm_u16(np.zeros((2, 2)), None)
        with self.assertRaises(C.SelfCheckError):
            C.depth_mm_u16(self.position([[-1.0]]), np.zeros((2, 2), np.uint8))

    def test_alpha8_and_rgb8_follow_the_official_quantisation(self):
        color = np.array([[[0.5, 1.2, -0.1, 0.999]]], np.float32)
        self.assertEqual(C.alpha8(color).tolist(), [[254]])
        self.assertEqual(C.rgb8(color).tolist(), [[[127, 255, 0]]])


@needs_numpy
class Ids(unittest.TestCase):
    def seg(self, ch1, dtype=np.uint32):
        ch1 = np.asarray(ch1)
        s = np.zeros(ch1.shape + (4,), dtype=dtype)
        s[..., 0] = 7
        s[..., 1] = ch1
        return s

    def test_actor_channel_kept_at_16_bits(self):
        ids, hi = C.ids_u16(self.seg([[0, 300], [65535, 2]]), 1)
        self.assertEqual(ids.dtype, np.uint16)
        self.assertEqual(ids.tolist(), [[0, 300], [65535, 2]])  # 300 is not wrapped as uint8 would
        self.assertEqual(hi, 65535)
        self.assertEqual(C.ids_u16(self.seg([[1]]), 0)[0].tolist(), [[7]])

    def test_overflow_raises(self):
        with self.assertRaises(C.IdOverflow):
            C.ids_u16(self.seg([[65536]]), 1)
        with self.assertRaises(C.IdOverflow):
            C.ids_u16(self.seg([[-1]], dtype=np.int32), 1)

    def test_float_and_shape_checks(self):
        self.assertEqual(C.ids_u16(self.seg([[3.0]], dtype=np.float32), 1)[0].tolist(), [[3]])
        with self.assertRaises(C.SelfCheckError):
            C.ids_u16(self.seg([[3.5]], dtype=np.float32), 1)
        with self.assertRaises(C.SelfCheckError):
            C.ids_u16(np.zeros((2, 2, 1), np.uint32), 1)

    def test_unknown_ids(self):
        table = [{"id": 1}, {"id": 5}]
        self.assertEqual(C.unknown_ids({0, 1, 5, 9, 3}, table), [3, 9])


class Steps(unittest.TestCase):
    def test_primitive_pattern_passes(self):
        # one primitive: start frame, frames after steps 1, 16, 31, 46, end frame after 50 steps; the next
        # primitive starts at the same simulation time (gap 0)
        steps = [0, 1, 16, 31, 46, 50, 50, 51, 66, 81, 90]
        st = C.step_stats(steps, 15)
        self.assertTrue(st["ok"], st["problems"])
        self.assertEqual(st["n_zero"], 1)
        self.assertEqual(st["n_eq_save_freq"], 5)
        self.assertEqual(st["n_lt_save_freq"], 5)
        self.assertEqual((st["diff_min"], st["diff_max"], st["mode_positive"]), (0, 15, 15))

    def test_failures(self):
        self.assertFalse(C.step_stats([0, 15, 10], 15)["ok"])  # decreasing
        self.assertFalse(C.step_stats([0, 30, 60, 90], 15)["ok"])  # double counting
        self.assertFalse(C.step_stats([-1, -1, -1], 15)["ok"])  # no counter
        self.assertFalse(C.step_stats([4, 4, 4], 15)["ok"])  # counter did not advance
        self.assertTrue(C.step_stats([0], 15)["ok"])

    def test_median_and_side(self):
        self.assertEqual(C.median([3, 1, 2]), 2)
        self.assertEqual(C.median([4, 1, 2, 3]), 2.5)
        self.assertIsNone(C.median([]))
        self.assertEqual([C.side_of_x(x) for x in (0.1, -0.1, 0.0, None)], ["right", "left", "center", None])


class Hooks(unittest.TestCase):
    def test_class_level_step_counter(self):
        class Scene:
            def __init__(self):
                self.t = 0

            def step(self):
                self.t += 1
                return "stepped"

        s = Scene()
        self.assertEqual(C.install_step_counter(s), "class")
        self.assertEqual(C.install_step_counter(Scene()), "class")  # idempotent, no double counting
        n0 = C.STEP["n"]
        self.assertEqual(s.step(), "stepped")
        s.step()
        self.assertEqual((C.STEP["n"] - n0, s.t), (2, 2))

    def test_instance_fallback_when_the_class_refuses(self):
        class Frozen(type):
            def __setattr__(cls, name, value):
                raise TypeError("immutable type")

        class Scene(metaclass=Frozen):
            def step(self):
                return 1

        s = Scene()
        self.assertEqual(C.install_step_counter(s), "instance")
        n0 = C.STEP["n"]
        s.step()
        self.assertEqual(C.STEP["n"] - n0, 1)

    def test_factory_wrapper_records_and_is_transparent(self):
        class Entity:
            def __init__(self, i, name):
                self.per_scene_id, self.name = i, name

        class Actor:
            def __init__(self, e):
                self.actor, self.config = e, {}

        made = []

        def create_actor(scene, pose, modelname, convex=False, is_static=False, model_id=0):
            a = Actor(Entity(10 + len(made), modelname))
            made.append(a)
            return a

        def rand_create_cluttered_actor(scene, modelname, modelid, **kw):
            return True, Actor(Entity(40, modelname))

        log = C.FactoryLog()
        f = C.wrap_factory(create_actor, "create_actor", log)
        self.assertIs(C.wrap_factory(f, "create_actor", log), f)
        out = f("scene", "pose", "001_bottle", model_id=19)
        self.assertIs(out, made[-1])
        f(scene="s", pose="p", modelname="020_hammer")  # default model_id 0 is applied
        g = C.wrap_factory(rand_create_cluttered_actor, "rand_create_cluttered_actor", log, clutter=True)
        self.assertEqual(g("s", modelname="cup", modelid=3)[0], True)
        self.assertEqual(log.by_id()[10], dict(seq=0, fn="create_actor", modelname="001_bottle", model_id=19))
        self.assertEqual(log.by_id()[11]["model_id"], 0)
        self.assertEqual(log.clutter_ids(), {40: dict(modelname="cup", model_id=3)})


# ---- duck-typed scene for the id table
class Ent:
    def __init__(self, i, name, components=()):
        self.per_scene_id, self.name, self.components = i, name, list(components)

    def get_name(self):
        return self.name

    def get_pose(self):
        class P:
            p = [0.2 if "bottle" in self.name else -0.1, 0.0, 0.75]
            q = [1, 0, 0, 0]

        return P()


class Link:
    def __init__(self, entity, parent=None):
        self.entity, self.parent = entity, parent

    def get_name(self):
        return self.entity.name


class Art:
    def __init__(self, links):
        self.links = links

    def get_links(self):
        return self.links

    def get_qpos(self):
        return []


class Joint:
    def __init__(self, child):
        self.child_link = child


class ActorW:
    def __init__(self, e):
        self.actor, self.config = e, {}


class CameraComponent:
    pass


class Scene:
    def __init__(self, ents):
        self.entities = ents


def fake_env():
    base = Link(Ent(1, "base_link"))
    l1 = Link(Ent(2, "fl_link1"), base)
    l2 = Link(Ent(3, "fl_link2"), l1)
    finger = Link(Ent(4, "fl_finger"), l2)
    r1 = Link(Ent(5, "fr_link1"), base)
    robot_art = Art([base, l1, l2, finger, r1])

    class Robot:
        left_entity = right_entity = robot_art
        left_arm_joints = [Joint(l1), Joint(l2)]
        right_arm_joints = [Joint(r1)]
        left_gripper = [(Joint(finger), 1.0, 0.0)]
        right_gripper = []

    bottle = Ent(10, "001_bottle")
    drawer_links = [Link(Ent(11, "cabinet_base")), Link(Ent(12, "drawer"))]

    class Env:
        pass

    env = Env()
    env.robot = Robot()
    env.bottle = ActorW(bottle)
    env.cabinet = Art(drawer_links)
    env.blocks = [ActorW(Ent(13, "box"))]
    env.table = Ent(20, "table")
    env.wall = ActorW(Ent(21, "wall"))
    env.cluttered_objs = []
    env.record_cluttered_objects = [{"object_type": "cup", "object_index": 2}]
    env.number = 3
    ents = [link.entity for link in robot_art.links] + [bottle] + [x.entity for x in drawer_links]
    ents += [
        env.blocks[0].actor,
        env.table,
        env.wall.actor,
        Ent(22, "ground"),
        Ent(30, "cup"),
        Ent(31, "plate"),
    ]
    ents += [Ent(40, "head_camera", [CameraComponent()]), Ent(41, "", [CameraComponent()])]
    env.scene = Scene(ents)
    return env


class IdTable(unittest.TestCase):
    def test_kinds_slots_and_models(self):
        env = fake_env()
        log = C.FactoryLog()
        log.objects.append((0, "create_actor", "001_bottle", 19, [10], env.bottle))
        log.clutter.append(("plate", 4, [31]))
        table, how = C.build_id_table(env, log)
        self.assertEqual(how, "entities")
        by = {r["id"]: r for r in table}
        self.assertEqual(
            [by[i]["kind"] for i in (1, 2, 3, 4, 5)],
            ["robot", "robot_left", "robot_left", "robot_left", "robot_right"],
        )
        self.assertEqual(by[4]["link"], "fl_finger")
        self.assertEqual(
            (by[10]["kind"], by[10]["slot"], by[10]["modelname"], by[10]["model_id"]),
            ("task_object", "bottle", "001_bottle", 19),
        )
        self.assertEqual(
            (by[12]["slot"], by[12]["link"], by[12]["model_source"]), ("cabinet", "drawer", "entity_name")
        )
        self.assertEqual(by[13]["slot"], "blocks[0]")
        self.assertEqual([by[i]["kind"] for i in (20, 21, 22)], ["scene"] * 3)
        self.assertEqual((by[30]["kind"], by[30].get("source")), ("distractor", "name_match"))
        self.assertEqual((by[31]["kind"], by[31]["model_id"]), ("distractor", 4))
        self.assertEqual((by[40]["kind"], by[40]["role"]), ("scene", "camera"))
        self.assertEqual(C.unknown_ids({0, 10, 99}, table), [99])

    def test_two_urdf_robot_sides_come_from_the_entity(self):
        env = fake_env()
        left, right = Art([Link(Ent(1, "a"))]), Art([Link(Ent(2, "b"))])

        class Robot:
            left_entity, right_entity = left, right

        env.robot = Robot()
        rows = C.robot_link_rows(env.robot)
        self.assertEqual((rows[1]["kind"], rows[2]["kind"]), ("robot_left", "robot_right"))

    def test_task_object_rows_and_primary(self):
        env = fake_env()
        log = C.FactoryLog()
        log.objects.append((1, "create_actor", "001_bottle", 19, [10], env.bottle))
        log.objects.append((0, "create_box", None, None, [13], env.blocks[0]))
        rows = C.task_object_rows(env, log)
        by = {r["slot"]: r for r in rows}
        self.assertEqual(sorted(by), ["blocks[0]", "bottle", "cabinet"])
        self.assertEqual((by["bottle"]["side"], by["bottle"]["model_id"]), ("right", 19))
        self.assertEqual(by["blocks[0]"]["side"], "left")
        self.assertEqual(C.primary_object(rows)["slot"], "blocks[0]")  # created first
        self.assertEqual(C.primary_object([{"slot": "x", "seq": None}])["slot"], "x")
        self.assertIsNone(C.primary_object([]))


def identity(**kw):
    d = dict(
        task="beat_block_hammer",
        task_config="demo_clean",
        mode="range",
        base=100,
        target=3,
        max_tries=10,
        seeds=None,
        purpose="test",
    )
    d.update(kw)
    return d


APPLIED_A01 = {
    "fix": "A01-bottle19-contact",
    "modelname": "001_bottle",
    "model_id": 19,
    "field": "contact_points_pose",
    "before": [[[1.0]]],
    "after": [[[2.0]]],
}
SKIPPED_A02 = {
    "fix": "A02-phone4-contact",
    "modelname": "077_phone",
    "model_id": 4,
    "skipped": "local y not up",
}
APPLIED_A02 = {
    "fix": "A02-phone4-contact",
    "modelname": "077_phone",
    "model_id": 4,
    "field": "contact_points_pose",
}


def fixrec(*entries):
    return {"enabled": ["A01-bottle19-contact"], "asset_overrides_applied": [dict(e) for e in entries]}


def record(seed, status, side="left", objs=(("bottle", "001_bottle", 19),), **kw):
    r = dict(
        seed=seed,
        status=status,
        worker=0,
        total_s=10.0,
        frames_saved=120 if status == "kept" else None,
        primary=dict(slot=objs[0][0], modelname=objs[0][1], model_id=objs[0][2], side=side),
        scene0=[dict(slot=s, modelname=m, model_id=i) for s, m, i in objs],
        info={"info": {"{A}": "x"}},
        robotwin=dict(tree="t1"),
        fix=dict(profile_sha256=None),
    )
    if status == "kept":
        r.update(hdf5_bytes=1000, sidecar=dict(bytes=5000))
    r.update(kw)
    return r


class CarryAndSummary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "carry")

    def tearDown(self):
        self.tmp.cleanup()

    def test_prepare_normalises_and_checks_identity(self):
        rc, out = quiet(C.prepare, self.root, identity(), "j1")
        self.assertEqual(rc, 0)
        ident = C.Carry(self.root).identity()
        self.assertEqual(
            (ident["sidecar"], ident["mesh_ids"], ident["embodiment_dir"], ident["sidecar_format"]),
            (True, False, "aloha_agilex", C.SIDECAR_FORMAT),
        )
        rc, out = quiet(C.prepare, self.root, identity(mesh_ids=True), "j2")
        self.assertEqual(rc, 2)
        self.assertIn("COLLECT_FATAL", out)
        rc, out = quiet(C.prepare, self.root, identity(target=5), "j3")
        self.assertEqual(rc, 0)
        self.assertEqual(C.Carry(self.root).identity()["target"], 5)
        census = C.normalize_identity(identity(phase1_only=True, mesh_ids=True))
        self.assertEqual(
            (census["sidecar"], census["mesh_ids"], census["sidecar_format"]), (False, False, None)
        )

    def test_worker_refuses_different_task_or_config_before_claim_or_import(self):
        rt = Path(self.tmp.name) / "rt"
        rt.mkdir()
        (rt / "collect_data.py").write_text("raise AssertionError('unexpected simulator import')\n")
        for size in (None, 4):
            root = Path(self.tmp.name) / f"carry-{size}"
            self.assertEqual(quiet(C.prepare, root, identity(shard_size=size), "j1")[0], 0)
            for field, override in (("task", "stamp_seal"), ("task_config", "demo_randomized")):
                with self.subTest(shard_size=size, mismatch=field):
                    requested = identity(**{field: override})
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-I",
                            str(PATH),
                            "worker",
                            "--carry",
                            str(root),
                            "--rt",
                            str(rt),
                            "--task",
                            requested["task"],
                            "--task-config",
                            requested["task_config"],
                            "--worker",
                            "0",
                            "--job",
                            "j1",
                        ],
                        text=True,
                        capture_output=True,
                        timeout=15,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("COLLECT_FATAL", result.stdout)
                    self.assertIn(field, result.stdout)
                    self.assertNotIn("COLLECT_SHARD_START", result.stdout)
                    self.assertEqual([p.name for p in root.rglob("*") if p.is_file()], ["identity.json"])

    def test_claims_next_seed_and_stale_moves(self):
        quiet(C.prepare, self.root, identity(), "j1")
        c = C.Carry(self.root)
        opts = dict(job="j1", worker=0)
        ident = c.identity()
        self.assertEqual(C.next_seed(c, ident, opts), 100)
        self.assertFalse(c.claim(100, "j1", 1))
        self.assertEqual(C.next_seed(c, ident, opts), 101)
        # seed 100 left files behind and no record: prepare moves them aside and frees the claim
        side = os.path.join(c.raw("beat_block_hammer"), "sidecar")
        os.makedirs(side)
        for name in (".episode_0000100.h5.tmp.123", "episode_0000100.h5", ".episode_0000101.h5.tmp.9"):
            Path(side, name).write_text("x")
        C.write_json(c.p("seeds", "101.json"), record(101, "expert_fail"))
        rc, out = quiet(C.prepare, self.root, identity(), "j2")
        self.assertIn("COLLECT_STALE seed=100", out)
        self.assertEqual(sorted(os.listdir(side)), [".episode_0000101.h5.tmp.9"])
        moved = os.listdir(c.p("stale", "j2-prepare", "seed100"))
        self.assertEqual(sorted(moved), [".episode_0000100.h5.tmp.123", "episode_0000100.h5"])
        self.assertEqual(C.next_seed(c, c.identity(), opts), 100)  # redone

    def test_next_seed_waits_and_stops(self):
        quiet(C.prepare, self.root, identity(target=2, max_tries=3), "j1")
        c = C.Carry(self.root)
        ident = c.identity()
        opts = dict(job="j1", worker=0)
        C.write_json(c.p("seeds", "100.json"), record(100, "kept"))
        c.claim(100, "j1", 0)
        c.claim(101, "j1", 0)  # in flight
        self.assertEqual(C.next_seed(c, ident, opts), "wait")
        C.write_json(c.p("seeds", "101.json"), record(101, "kept"))
        self.assertIsNone(C.next_seed(c, ident, opts))
        quiet(C.prepare, os.path.join(self.tmp.name, "l"), identity(mode="list", seeds=[7, 3]), "j1")
        cl = C.Carry(os.path.join(self.tmp.name, "l"))
        got = [C.next_seed(cl, cl.identity(), opts) for _ in range(3)]
        self.assertEqual(got, [7, 3, None])

    def test_summarize_groups_and_official_files(self):
        quiet(C.prepare, self.root, identity(), "j1")
        c = C.Carry(self.root)
        recs = [
            record(
                100,
                "kept",
                "left",
                (("bottle", "001_bottle", 19), ("pad", "box", None)),
                fix=dict(record=fixrec(APPLIED_A01, SKIPPED_A02)),
            ),
            record(101, "kept", "right", fix=dict(record=fixrec(SKIPPED_A02, APPLIED_A02, APPLIED_A02))),
            record(102, "sidecar_error", "right", fix=dict(record=fixrec(APPLIED_A01))),
            record(103, "replay_fail"),
        ]
        for r in recs:
            C.write_json(c.p("seeds", f"{r['seed']}.json"), r)
        os.makedirs(c.raw("beat_block_hammer"))
        rc, out = quiet(C.summarize, self.root, True)
        self.assertEqual(rc, 0)
        m = json.loads(Path(c.p("manifest.json")).read_text())
        self.assertEqual(m["kept_by_side"], {"left": 1, "right": 1})
        self.assertEqual(m["kept_by_variant"], {"001_bottle/19": 2, "box/None": 1})
        self.assertEqual(m["by_status"]["sidecar_error"], 1)
        self.assertEqual((m["sidecar_bytes"], m["robotwin_trees"]), (10000, ["t1"]))
        self.assertIn("COLLECT_TOTAL kept=2/3 tried=4", out)
        self.assertIn('COLLECT_GROUP by=side {"left": 1, "right": 1}', out)
        self.assertEqual(m["kept_with_asset_override"], {"A01-bottle19-contact": 1, "A02-phone4-contact": 1})
        self.assertIn('COLLECT_GROUP by=fix {"A01-bottle19-contact": 1, "A02-phone4-contact": 1}', out)
        self.assertEqual(Path(c.raw("beat_block_hammer"), "seed.txt").read_text(), "100 101 ")
        info = json.loads(Path(c.raw("beat_block_hammer"), "scene_info.json").read_text())
        self.assertEqual(sorted(info), ["episode_100", "episode_101"])

    def test_summary_line(self):
        r = record(5, "kept", sidecar=dict(bytes=2_500_000, selfcheck_failed=[]), error=None)
        line = C.summary_line(dict(r, plan_s=1, replay_s=2))
        self.assertTrue(line.startswith("COLLECT_EP seed=5 w=0 status=kept frames=120 side=left"))
        self.assertIn("primary=001_bottle/19", line)
        self.assertIn("sidecar_mb=2.5 selfcheck=ok", line)
        bad = C.summary_line(
            dict(record(6, "sidecar_error"), sidecar=dict(selfcheck_failed=["sim_step"]), error="e")
        )
        self.assertIn("selfcheck=fail:sim_step", bad)
        self.assertTrue(line.endswith("selfcheck=ok fix_applied=- fix_skipped=-"))  # module absent
        r = record(7, "kept", fix=dict(record=fixrec(APPLIED_A01, SKIPPED_A02, SKIPPED_A02)))
        self.assertIn("fix_applied=1 fix_skipped=2", C.summary_line(r))
        self.assertIn(
            "fix_applied=0 fix_skipped=0", C.summary_line(record(8, "kept", fix=dict(record=fixrec())))
        )


class FakeFixes:
    """Stand-in for envs._mp_fixes: a module-level log that setup_demo appends to."""

    def __init__(self):
        self.log, self.calls = [], []

    def reset_asset_record(self):
        self.calls.append("reset")
        self.log.clear()

    def record(self):
        self.calls.append("record")
        return fixrec(*self.log)


class FakeEnv:
    """Just enough of a RoboTwin task for one_seed with the sidecar off."""

    def __init__(self, root, fixes, phase2_entries=None):
        self.root, self.fixes, self.phase = root, fixes, 0
        self.phase2_entries = phase2_entries
        self.plan_success, self.FRAME_IDX = True, 0

    def setup_demo(self, now_ep_num, seed, **args):
        self.phase += 1
        self.fixes.calls.append(f"setup{self.phase}")
        self.save_dir, self.ep_num = args["save_path"], now_ep_num
        entries = (
            self.phase2_entries if (self.phase == 2 and self.phase2_entries is not None) else [APPLIED_A01]
        )
        self.fixes.log.extend(dict(e) for e in entries)

    def play_once(self):
        self.FRAME_IDX = 3
        return {"info": {"{A}": "001_bottle/base19"}}

    def check_success(self):
        return True

    def planned_joints_legal(self):
        return True, 0.0

    def save_traj_data(self, seed):
        pass

    def load_tran_data(self, seed):
        return {"left_joint_path": [], "right_joint_path": []}

    def set_path_lst(self, args):
        pass

    def close_env(self, clear_cache=False):
        pass

    def merge_pkl_to_hdf5_video(self, instructions=None):
        os.makedirs(os.path.join(self.save_dir, "data"), exist_ok=True)
        Path(self.save_dir, "data", f"episode_{self.ep_num:07d}.hdf5").write_bytes(b"hdf5")

    def remove_data_cache(self):
        pass


class FakeCd:
    class UnStableError(Exception):
        pass

    @staticmethod
    def build_episode_instructions(args, info, idx, seed):
        return {"seen": ["pick the bottle"], "unseen": []}


class FixRecordPerEpisode(unittest.TestCase):
    def test_helpers(self):
        self.assertIsNone(C.fix_reset(None))
        self.assertIsNone(C.fix_record(None))
        self.assertEqual(C.asset_override_counts(None), (None, None))
        self.assertEqual(C.asset_override_counts(fixrec(APPLIED_A01, SKIPPED_A02, APPLIED_A02)), (2, 1))
        self.assertEqual(C.applied_fix_ids(fixrec(SKIPPED_A02, APPLIED_A01)), {"A01-bottle19-contact"})
        self.assertEqual(C.applied_fix_ids({"error": "x"}), set())

        class Broken:
            def reset_asset_record(self):
                raise RuntimeError("boom")

            def record(self):
                return fixrec()

        err = C.fix_reset(Broken())
        self.assertIn("RuntimeError", err)
        self.assertEqual(C.fix_record(Broken(), err)["reset_error"], err)
        self.assertEqual(C.fix_record(object()), {"error": "no record()"})

    def run_seed(self, fixes, env_entries=None, curobo=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = os.path.join(tmp.name, "carry")
        quiet(C.prepare, root, identity(sidecar=False), "j1")
        carry = C.Carry(root)
        env = FakeEnv(root, fixes if fixes is not None else FakeFixes(), env_entries)
        ctx = dict(
            factory_log=C.FactoryLog(),
            fix=dict(profile_sha256="abc", module="present" if fixes else "absent", record=None),
            fix_module=fixes,
            robotwin=dict(head="h", tree="t", dirty=0),
            sidecar=False,
            step_mode=None,
            curobo=curobo,
        )
        opts = dict(ctx=ctx, worker=0, job="j1", phase1_only=False, preview=0, sidecars_done=0)
        base = dict(save_path=carry.raw("beat_block_hammer"), save_freq=15)
        rec = C.Recorder(ctx)
        row, out = quiet(C.one_seed, FakeCd, env, base, 100, carry, "beat_block_hammer", rec, opts, False)
        return row, out, env

    def test_record_is_taken_per_episode_after_a_reset(self):
        fixes = FakeFixes()
        fixes.log.append(dict(APPLIED_A02))  # left over from an earlier episode: must not leak in
        row, out, _ = self.run_seed(fixes)
        self.assertEqual(row["status"], "kept")
        self.assertEqual(fixes.calls, ["reset", "setup1", "record", "reset", "setup2", "record"])
        self.assertEqual(row["fix"]["record"], fixrec(APPLIED_A01))
        self.assertNotIn("record_phase1", row["fix"])
        self.assertNotIn("fix_record_phases", out)
        self.assertIn("fix_applied=1 fix_skipped=0", C.summary_line(row))

    def test_phase_difference_is_kept_and_warned(self):
        row, out, _ = self.run_seed(FakeFixes(), env_entries=[SKIPPED_A02])
        self.assertEqual(row["fix"]["record"], fixrec(SKIPPED_A02))
        self.assertEqual(row["fix"]["record_phase1"], fixrec(APPLIED_A01))
        self.assertEqual(out.count("COLLECT_SELFCHECK check=fix_record_phases result=WARN"), 1)

    def test_curobo_state_goes_into_the_seed_record(self):
        state = {"p02": False, "package": None, "overlay": None, "applied_tree": None, "marker_sha256": None}
        fixes = FakeFixes()
        fixes.curobo_state = lambda: state
        self.assertEqual(C.curobo_state(fixes), state)
        self.assertIsNone(C.curobo_state(None))
        self.assertIsNone(C.curobo_state(FakeFixes()))  # tree without P02

        class Broken(FakeFixes):
            def curobo_state(self):
                raise RuntimeError("overlay")

        self.assertIn("RuntimeError", C.curobo_state(Broken())["error"])
        self.assertNotIn("curobo", C.IDENTITY_KEYS)
        row, _, _ = self.run_seed(fixes, curobo=state)
        self.assertEqual(row["fix"]["curobo"], state)
        row, _, _ = self.run_seed(None)
        self.assertIsNone(row["fix"]["curobo"])

    def test_clean_upstream_tree(self):
        row, out, env = self.run_seed(None)
        self.assertEqual(row["status"], "kept")
        self.assertIsNone(row["fix"]["record"])
        self.assertNotIn("record_phase1", row["fix"])
        self.assertIn("fix_applied=- fix_skipped=-", C.summary_line(row))
        self.assertEqual(env.fixes.calls, ["setup1", "setup2"])  # nothing was reset or recorded


PLANNER_GONE = "'Robot' object has no attribute 'left_planner'"


class HealthEnv(FakeEnv):
    """FakeEnv whose setup_demo raises for the given (seed, phase) pairs; phase 0 = both phases."""

    def __init__(self, root, broken=(), play_raises=False, unstable_phase2=False):
        super().__init__(root, FakeFixes())
        self.broken, self.play_raises, self.unstable_phase2 = set(broken), play_raises, unstable_phase2
        self.seen = []

    def setup_demo(self, now_ep_num, seed, **args):
        phase = 2 if args.get("save_data") else 1
        self.seen.append((seed, phase))
        if (seed, phase) in self.broken or (seed, 0) in self.broken:
            raise AttributeError(PLANNER_GONE)
        if self.unstable_phase2 and phase == 2:
            raise FakeCd.UnStableError("unstable on replay")
        super().setup_demo(now_ep_num, seed, **args)

    def play_once(self):
        if self.play_raises:
            raise RuntimeError("planner crashed")
        return super().play_once()


class WorkerHealth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "carry")
        quiet(C.prepare, self.root, identity(sidecar=False, base=0, target=3, max_tries=10), "j1")
        self.carry = C.Carry(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def one(self, env, seed=0):
        ctx = dict(
            factory_log=C.FactoryLog(),
            fix=dict(profile_sha256=None, module="absent", record=None),
            fix_module=None,
            robotwin=dict(head=None, tree=None, dirty=None),
            sidecar=False,
            step_mode=None,
        )
        opts = dict(ctx=ctx, worker=0, job="j1", phase1_only=False, preview=0, sidecars_done=0)
        base = dict(save_path=self.carry.raw("beat_block_hammer"), save_freq=15)
        row, _ = quiet(
            C.one_seed, FakeCd, env, base, seed, self.carry, "beat_block_hammer", C.Recorder(ctx), opts, False
        )
        return row

    def test_where_the_exception_came_from(self):
        row = self.one(HealthEnv(self.root, broken={(0, 1)}))
        self.assertEqual((row["status"], row["error_stage"]), ("setup_error", "phase1_setup"))
        self.assertIn("left_planner", row["error"])
        row = self.one(HealthEnv(self.root, play_raises=True))
        self.assertEqual((row["status"], row["error_stage"]), ("error", "phase1_run"))
        row = self.one(HealthEnv(self.root, broken={(0, 2)}))
        self.assertEqual((row["status"], row["error_stage"]), ("setup_error", "phase2_setup"))
        row = self.one(HealthEnv(self.root, unstable_phase2=True))
        self.assertEqual((row["status"], row["error_stage"]), ("replay_error", "phase2_setup"))
        self.assertIn("setup_error", C.STATUSES)

    def loop(self, env, job="j1", worker=0):
        opts = dict(
            cd=FakeCd,
            carry=self.root,
            worker=worker,
            job=job,
            wait_s=0.0,
            preview=0,
            rt=self.tmp.name,
            task_config="demo_clean",
        )
        args = dict(
            task_name="beat_block_hammer",
            save_path=os.path.join(self.tmp.name, "data", "aloha_agilex"),
            save_freq=15,
            clear_cache_freq=5,
        )
        buf = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(buf):
            try:
                C.seed_loop(env, args, opts)
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue()

    def test_two_consecutive_setup_errors_release_both_seeds_and_exit_3(self):
        env = HealthEnv(self.root, broken={(s, 0) for s in range(100)})
        code, out = self.loop(env)
        self.assertEqual(code, 3)
        self.assertEqual([s for s, _ in env.seen], [0, 1])  # stopped after two seeds, not 78
        self.assertIn(
            "COLLECT_FATAL worker unhealthy: 2 consecutive setup errors (AttributeError: " + PLANNER_GONE, out
        )
        self.assertIn("seed0=released seed1=released", out)
        c = self.carry
        self.assertEqual(sorted(os.listdir(c.p("released"))), ["0", "1"])
        self.assertEqual(c.records(), {})
        self.assertEqual(c.claimed(), set())
        stale = sorted(os.listdir(c.p("stale", "j1-w0-unhealthy")))
        self.assertEqual(stale, ["claim-0", "claim-1", "seed0.json", "seed1.json"])
        marker = json.loads(Path(c.p("released", "0")).read_text())
        self.assertEqual((marker["job"], marker["worker"]), ("j1", 0))
        # a healthy worker redoes them
        ok = HealthEnv(self.root)
        code, out = self.loop(ok, job="j2")
        self.assertEqual(code, 0)
        self.assertEqual([s for s, p in ok.seen if p == 1], [0, 1, 2])
        self.assertEqual({s: r["status"] for s, r in c.records().items()}, {0: "kept", 1: "kept", 2: "kept"})

    def test_a_seed_is_released_only_once(self):
        self.loop(HealthEnv(self.root, broken={(s, 0) for s in range(100)}))
        code, out = self.loop(HealthEnv(self.root, broken={(s, 0) for s in range(100)}), job="j2", worker=1)
        self.assertEqual(code, 3)
        self.assertIn("seed0=kept seed1=kept", out)
        recs = self.carry.records()
        self.assertEqual({s: r["status"] for s, r in recs.items()}, {0: "setup_error", 1: "setup_error"})
        self.assertFalse(os.path.exists(self.carry.p("stale", "j2-w1-unhealthy")))
        ok = HealthEnv(self.root)
        self.loop(ok, job="j3")
        self.assertEqual([s for s, p in ok.seen if p == 1], [2, 3, 4])  # 0 and 1 stay recorded failures
        rc, out = quiet(C.summarize, self.root)
        self.assertIn('"setup_error": 2', out)

    def test_single_setup_error_then_a_good_seed_goes_on(self):
        env = HealthEnv(self.root, broken={(1, 0)})
        code, out = self.loop(env)
        self.assertEqual(code, 0)
        self.assertNotIn("unhealthy", out)
        recs = self.carry.records()
        self.assertEqual(recs[1]["status"], "setup_error")
        self.assertEqual(sum(r["status"] == "kept" for r in recs.values()), 3)
        self.assertEqual(os.listdir(self.carry.p("released")), [])


def shard_ident(**kw):
    return C.normalize_identity(identity(shard_size=4, **kw))


def put_record(c, seed, status, shard=None):
    """A seed record plus the official files a kept episode leaves in raw/."""
    r = record(seed, status)
    if shard is not None:
        r.update(shard_index=shard, shard_pos=0, shard_size=4, shard_base=100, shard_attempt=1)
    C.write_json(c.p("seeds", f"{seed}.json"), r)
    if status == "kept":
        d = os.path.join(c.raw("beat_block_hammer"), "data")
        os.makedirs(d, exist_ok=True)
        Path(d, f"episode_{seed:07d}.hdf5").write_text(f"hdf5 {seed}")


def run_shard(c, ident, i, outcome, job="j1", worker=0):
    """What one shard process does, without the simulator: claim, a record per seed, commit."""
    seeds = C.shard_seeds(ident, i)
    assert c.claim_shard(i, dict(job=job, worker=worker, seeds=seeds, attempt=len(c.shard_rollbacks(i)) + 1))
    for s in seeds:
        put_record(c, s, outcome(s), i)
    kept = [s for s in seeds if outcome(s) == "kept"]
    c.commit_shard(i, dict(index=i, seeds=seeds, kept=kept))


class FixedShards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "carry")

    def tearDown(self):
        self.tmp.cleanup()

    def test_identity(self):
        i = shard_ident()
        self.assertEqual((i["shard_size"], i["shard_base"]), (4, 100))  # base by default
        self.assertEqual(
            C.normalize_identity(identity(mode="list", seeds=[3, 9], shard_size=2))["shard_base"], 0
        )
        self.assertNotIn("shard_size", C.normalize_identity(identity()))  # dynamic claims: unchanged identity
        for bad in (dict(shard_size=0), dict(shard_size="4"), dict(shard_size=4, shard_base=101)):
            with self.assertRaises(ValueError):
                C.normalize_identity(identity(**bad))
        with self.assertRaises(ValueError):
            C.normalize_identity(identity(shard_base=3))
        rc, out = quiet(C.prepare, self.root, identity(shard_size=4), "j1")
        self.assertEqual(rc, 0)
        self.assertIn("shard_size=4 shard_base=100 committed=0 rolled_back=[] blocked=[]", out)
        for other in (identity(shard_size=5), identity(shard_size=4, shard_base=96), identity()):
            rc, out = quiet(C.prepare, self.root, other, "j2")
            self.assertEqual(rc, 2, other)
            self.assertIn("COLLECT_FATAL identity differs", out)
        rc, _ = quiet(C.prepare, os.path.join(self.tmp.name, "dyn"), identity(), "j1")
        rc, out = quiet(C.prepare, os.path.join(self.tmp.name, "dyn"), identity(shard_size=4), "j2")
        self.assertEqual(rc, 2)
        rc, out = quiet(
            C.main,
            ["prepare", "--carry", os.path.join(self.tmp.name, "cli"), "--identity", json.dumps(identity())]
            + ["--job", "j1", "--shard-size", "4"],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(C.Carry(os.path.join(self.tmp.name, "cli")).identity()["shard_size"], 4)

    def test_seeds_and_indices(self):
        i = shard_ident(base=102, max_tries=7, shard_base=100)
        self.assertEqual(C.shard_indices(i), [0, 1, 2])  # seeds 102..108, whole shards
        self.assertEqual(C.shard_seeds(i, 0), [102, 103])
        self.assertEqual(C.shard_seeds(i, 2), [108, 109, 110, 111])
        lst = C.normalize_identity(identity(mode="list", seeds=[9, 2, 3, 11], shard_size=4))
        self.assertEqual(C.shard_indices(lst), [0, 2])
        self.assertEqual((C.shard_seeds(lst, 0), C.shard_seeds(lst, 2)), ([2, 3], [9, 11]))

    def test_next_shard(self):
        i = shard_ident(target=3, max_tries=12)  # shards 0, 1, 2 = 100..111
        self.assertEqual(C.next_shard(i, {}, {}, {}), ("claim", 0))
        self.assertEqual(C.next_shard(i, {}, {0: {}}, {}), ("wait", "inflight_may_reach_target"))
        self.assertEqual(C.next_shard(i, {0: {"kept": [100]}}, {0: {}}, {}), ("claim", 1))
        commits = {0: {"kept": [100]}, 1: {"kept": [105]}}
        self.assertEqual(C.next_shard(i, commits, {0: {}, 1: {}}, {}), ("claim", 2))
        self.assertEqual(C.next_shard(i, commits, {0: {}, 1: {}, 2: {}}, {}), ("wait", "inflight"))
        commits[2] = {"kept": []}
        self.assertEqual(C.next_shard(i, commits, {0: {}, 1: {}, 2: {}}, {}), ("none", "max_tries"))
        done = {0: {"kept": [100, 101]}, 1: {"kept": [104]}}
        self.assertEqual(C.next_shard(i, done, {0: {}, 1: {}}, {}), ("none", "target_reached"))
        # a gap (shard 0 rolled back) is filled first, whatever was committed after it
        self.assertEqual(C.next_shard(i, {1: {"kept": [104, 105, 106]}}, {1: {}}, {}), ("claim", 0))
        self.assertEqual(C.next_shard(i, {}, {}, {0: 3}), ("none", "blocked:0"))
        self.assertEqual(C.next_shard(i, {}, {0: {}}, {}, speculate=1), ("claim", 1))  # speculative
        self.assertEqual(
            C.next_shard(i, {}, {0: {}, 1: {}}, {}, speculate=1), ("wait", "inflight_may_reach_target")
        )
        self.assertEqual(C.next_shard(i, done, {0: {}, 1: {}}, {}, speculate=5), ("none", "target_reached"))
        lst = C.normalize_identity(identity(mode="list", seeds=[1, 9], shard_size=4, base=0))
        self.assertEqual(C.next_shard(lst, {}, {0: {}}, {}), ("claim", 2))
        self.assertEqual(C.next_shard(lst, {0: {}}, {0: {}, 2: {}}, {}), ("wait", "inflight"))
        self.assertEqual(C.next_shard(lst, {0: {}, 2: {}}, {0: {}, 2: {}}, {}), ("none", "all_committed"))

    def test_view(self):
        i = shard_ident(target=3, max_tries=16)  # shards 0..3 = 100..115
        st = {s: ("kept" if s % 2 == 0 else "expert_fail") for s in range(100, 112)}
        v = C.shard_view(i, {0: {}, 1: {}, 2: {}}, st)
        self.assertEqual((v["dataset"], v["deciding_shard"], v["decided"]), ([100, 102, 104], 1, True))
        self.assertEqual(v["surplus"], [106, 108, 110])  # rest of the deciding shard and shard 2
        v = C.shard_view(i, {0: {}, 2: {}}, st)
        self.assertEqual(
            (v["dataset"], v["decided"], v["pending"], v["surplus"]), ([100, 102], False, [108, 110], [])
        )
        v = C.shard_view(i, {0: {}, 1: {}, 3: {}}, {**st, 112: "kept"})
        self.assertEqual((v["dataset"], v["surplus"]), ([100, 102, 104], [106, 112]))

    def test_dataset_does_not_depend_on_workers_order_or_preemption(self):
        def outcome(s):
            return "kept" if (s * 7) % 5 in (0, 3) else "expert_fail"

        results, beyond, preempted = [], [], []
        for trial, workers in enumerate((1, 2, 3, 5, 8)):
            root = os.path.join(self.tmp.name, f"c{trial}")
            quiet(C.prepare, root, identity(shard_size=4, target=9, max_tries=80), "j0")
            c = C.Carry(root)
            rng = __import__("random").Random(trial)
            running, job = [], 0
            while True:
                while len(running) < workers:
                    ident = c.identity()
                    fails = {i: c.shard_failures(i) for i in C.shard_indices(ident)}
                    what, i = C.next_shard(ident, c.shard_commits(), c.shard_claims(), fails, trial % 3)
                    if what != "claim":
                        break
                    c.claim_shard(i, dict(job=f"j{job}", worker=len(running), seeds=C.shard_seeds(ident, i)))
                    running.append(i)
                if not running:
                    break
                i = running.pop(rng.randrange(len(running)))  # shards finish in any order
                if rng.random() < 0.3:  # preempted mid-shard: half its records written, then prepare
                    for s in C.shard_seeds(c.identity(), i)[:2]:
                        put_record(c, s, outcome(s), i)
                    for j in running:  # the whole job is gone
                        put_record(c, C.shard_seeds(c.identity(), j)[0], "kept", j)
                    running = []
                    job += 1
                    quiet(C.prepare, root, identity(shard_size=4, target=9, max_tries=80), f"j{job}")
                    continue
                c.p("shards", "claims", str(i)) and os.remove(c.p("shards", "claims", str(i)))
                run_shard(c, c.identity(), i, outcome, job=f"j{job}")
            quiet(C.summarize, root, True)
            m = json.loads(Path(c.p("manifest.json")).read_text())
            results.append((m["kept_seeds"], Path(c.raw("beat_block_hammer"), "seed.txt").read_text()))
            beyond.append(any(i > m["shards"]["deciding_shard"] for i in m["shards"]["committed"]))
            preempted.append(job)
            data = sorted(os.listdir(os.path.join(c.raw("beat_block_hammer"), "data")))
            self.assertEqual(data, [f"episode_{s:07d}.hdf5" for s in m["kept_seeds"]])
        want = sorted(s for s in range(100, 200) if outcome(s) == "kept")[:9]
        self.assertEqual(results[0][0], want)
        self.assertTrue(all(r == results[0] for r in results), results)
        self.assertTrue(any(beyond) and any(preempted), (beyond, preempted))  # both paths were exercised

    def test_surplus_moves_aside_and_back(self):
        quiet(C.prepare, self.root, identity(shard_size=4, target=3, max_tries=12), "j1")
        c = C.Carry(self.root)
        ident = c.identity()
        for i in (0, 1, 2):  # three workers ran three shards in parallel
            run_shard(c, ident, i, lambda s: "kept" if s % 2 == 0 else "expert_fail")
        rc, out = quiet(C.summarize, self.root, True)
        self.assertIn("COLLECT_TOTAL kept=3/3 tried=12", out)
        self.assertIn("shards_committed=3 decided=True deciding_shard=1 surplus=3 pending=0", out)
        recs = c.records()
        self.assertEqual([s for s in sorted(recs) if recs[s]["status"] == "surplus"], [106, 108, 110])
        self.assertEqual(recs[106]["surplus"]["was"], "kept")
        self.assertEqual(Path(c.raw("beat_block_hammer"), "seed.txt").read_text(), "100 102 104 ")
        tag = recs[106]["surplus"]["tag"]
        self.assertEqual(os.listdir(c.p("stale", tag, "seed106")), ["episode_0000106.hdf5"])
        m = json.loads(Path(c.p("manifest.json")).read_text())
        self.assertEqual((m["by_status"]["surplus"], m["shards"]["surplus_seeds"]), (3, [106, 108, 110]))
        quiet(C.summarize, self.root, True)  # idempotent
        self.assertEqual(len(os.listdir(c.p("stale"))), 1)
        quiet(C.prepare, self.root, identity(shard_size=4, target=5, max_tries=12), "j2")
        rc, out = quiet(C.summarize, self.root, True)
        self.assertIn("kept=5/5", out)
        recs = c.records()
        self.assertEqual(
            (recs[106]["status"], recs[108]["status"], recs[110]["status"]), ("kept", "kept", "surplus")
        )
        self.assertTrue(
            os.path.exists(os.path.join(c.raw("beat_block_hammer"), "data", "episode_0000106.hdf5"))
        )
        self.assertEqual(recs[106]["surplus_history"][0]["tag"], tag)

    def test_prepare_and_release_roll_back_uncommitted_shards(self):
        quiet(C.prepare, self.root, identity(shard_size=4, target=3, max_tries=12), "j1")
        c = C.Carry(self.root)
        ident = c.identity()
        run_shard(c, ident, 0, lambda s: "kept")
        for i, w in ((1, 0), (2, 1)):
            c.claim_shard(i, dict(job="j1", worker=w, seeds=C.shard_seeds(ident, i), attempt=1))
            put_record(c, C.shard_seeds(ident, i)[0], "kept", i)
        rc, out = quiet(
            C.main, ["release", "--carry", self.root, "--job", "j1", "--worker", "0", "--rc", "139"]
        )
        self.assertIn("COLLECT_SHARD_RELEASE job=j1 w=0 rc=139 reason=crash shards=[1]", out)
        stale = c.p("stale", "j1-shard1-a1-crash")
        self.assertEqual(sorted(os.listdir(stale)), ["seed104", "seed104.json", "shard-claim-1"])
        self.assertEqual(c.shard_failures(1), 1)
        self.assertEqual(sorted(c.shard_claims()), [0, 2])
        put_record(c, 113, "kept", 3)  # a record without a claim (its claim was lost)
        rc, out = quiet(C.prepare, self.root, ident, "j2")
        self.assertIn("rolled_back=[2, 3]", out)
        self.assertEqual(sorted(c.records()), [100, 101, 102, 103])
        self.assertEqual(c.shard_failures(2), 0)
        rc, out = quiet(C.summarize, self.root)
        self.assertIn("kept=3/3", out)

    def test_worker_claims_before_the_simulator_and_rolls_back_a_crash(self):
        quiet(C.prepare, self.root, identity(shard_size=4, target=3, max_tries=8), "j1")
        c = C.Carry(self.root)
        cwd, path, term = os.getcwd(), list(sys.path), __import__("signal").getsignal(15)
        rt = os.path.join(self.tmp.name, "rt")  # no scripts/collect_data.py: the import fails
        os.makedirs(rt)
        args = types.SimpleNamespace(
            carry=self.root, rt=rt, task="beat_block_hammer", task_config="demo_clean", worker=1, job="j1"
        )
        args.wait_s, args.preview = 0.0, 0
        try:
            with self.assertRaises(ImportError), contextlib.redirect_stdout(io.StringIO()) as out:
                C.worker(args)
        finally:
            os.chdir(cwd)
            sys.path[:] = path
            __import__("signal").signal(15, term)
            C.SHARD["index"] = None
        self.assertIn("COLLECT_SHARD_START w=1 job=j1", out.getvalue())
        self.assertIn("COLLECT_SHARD_ROLLBACK w=1 job=j1 shard=0 reason=crash", out.getvalue())
        self.assertEqual(c.shard_failures(0), 1)
        self.assertEqual(c.shard_claims(), {})
        ident = c.identity()
        run_shard(c, ident, 0, lambda s: "kept")
        rc, out = quiet(C.worker, args)
        self.assertEqual(rc, C.EXIT_NO_SHARD)
        self.assertIn("why=target_reached", out)


class ShardSeedLoop(unittest.TestCase):
    """seed_loop with a claimed shard: one shard, commit marker, rollback on the health rule."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "carry")
        quiet(
            C.prepare, self.root, identity(sidecar=False, base=0, target=3, max_tries=8, shard_size=4), "j1"
        )
        self.carry = C.Carry(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def loop_shard(self, env, i=0, job="j1", worker=0):
        ident = self.carry.identity()
        seeds = C.shard_seeds(ident, i)
        attempt = len(self.carry.shard_rollbacks(i)) + 1
        self.assertTrue(self.carry.claim_shard(i, dict(job=job, worker=worker, seeds=seeds, attempt=attempt)))
        shard = dict(index=i, seeds=seeds, size=4, base=0, attempt=attempt, utc="u", committed=False)
        opts = dict(
            cd=FakeCd,
            carry=self.root,
            worker=worker,
            job=job,
            wait_s=0.0,
            preview=0,
            rt=self.tmp.name,
            task_config="demo_clean",
            shard=shard,
        )
        args = dict(
            task_name="beat_block_hammer",
            save_path=os.path.join(self.tmp.name, "data", "aloha_agilex"),
            save_freq=15,
            clear_cache_freq=5,
        )
        buf = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(buf):
            try:
                C.seed_loop(env, args, opts)
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue()

    def test_two_consecutive_setup_errors_release_both_seeds_and_exit_3(self):
        env = HealthEnv(self.root, broken={(1, 0), (2, 0)})
        code, out = self.loop_shard(env)
        self.assertEqual(code, 3)
        self.assertEqual([s for s, p in env.seen if p == 1], [0, 1, 2])
        self.assertIn("COLLECT_FATAL worker unhealthy: 2 consecutive setup errors (AttributeError:", out)
        self.assertIn(
            "COLLECT_SHARD_ROLLBACK w=0 job=j1 shard=0 reason=unhealthy records_moved=[0, 1, 2]", out
        )
        c = self.carry
        self.assertEqual((c.records(), c.shard_claims(), c.shard_commits()), ({}, {}, {}))
        self.assertEqual(os.listdir(c.p("released")), [])  # the per-seed rule is not used with shards
        stale = c.p("stale", "j1-shard0-a1-unhealthy")
        self.assertTrue(os.path.isdir(os.path.join(stale, "seed0")))  # seed 0's official files
        ok = HealthEnv(self.root)
        code, out = self.loop_shard(ok, job="j2", worker=1)
        self.assertEqual(code, 0)
        self.assertEqual([s for s, p in ok.seen if p == 1], [0, 1, 2, 3])  # from the shard's first seed
        recs = c.records()
        self.assertEqual(
            [(s, r["shard_index"], r["shard_pos"], r["shard_attempt"]) for s, r in sorted(recs.items())],
            [(0, 0, 0, 2), (1, 0, 1, 2), (2, 0, 2, 2), (3, 0, 3, 2)],
        )
        marker = c.shard_commits()[0]
        self.assertEqual((marker["kept"], marker["attempt"], marker["worker"]), ([0, 1, 2, 3], 2, 1))
        self.assertIn("COLLECT_SHARD_COMMIT w=1 job=j2 shard=0 seeds=0..3 n=4 kept=4", out)
        self.assertIn("COLLECT_WORKER_DONE w=1 seeds_this_worker=4 shard=0 committed=1", out)

    def test_single_setup_error_then_a_good_seed_goes_on(self):
        code, out = self.loop_shard(HealthEnv(self.root, broken={(1, 0)}))
        self.assertEqual(code, 0)
        self.assertEqual(self.carry.records()[1]["status"], "setup_error")
        self.assertEqual(self.carry.shard_commits()[0]["statuses"]["1"], "setup_error")


@needs_numpy
class JsonAndPreview(unittest.TestCase):
    def test_jsonable(self):
        obj = {
            "a": np.float32(1.5),
            "b": np.arange(3),
            "c": {3, 1},
            "d": (1, 2),
            "e": np.int64(4),
            "f": Path("x"),
        }
        self.assertEqual(
            json.loads(C.dumps(obj)), {"a": 1.5, "b": [0, 1, 2], "c": [1, 3], "d": [1, 2], "e": 4, "f": "x"}
        )

    def test_preview_mosaic(self):
        rgb = np.zeros((240, 320, 3), np.uint8)
        rgb[..., 0] = 200
        depth = np.zeros((240, 320), np.uint16)
        depth[:, 100:] = np.linspace(400, 1200, 220, dtype=np.uint16)
        ids = np.zeros((240, 320), np.uint16)
        ids[50:, :] = 17
        img = C.preview_image([(rgb, depth, ids)] * 3)
        self.assertEqual((img.shape, img.dtype), ((360, 480, 3), np.uint8))
        self.assertEqual(img[0, 0].tolist(), [200, 0, 0])
        self.assertEqual(img[0, 160].tolist(), [0, 0, 0])  # invalid depth is black
        self.assertEqual(img[0, 320].tolist(), [0, 0, 0])  # id 0 is black
        self.assertTrue(img[119, 479].any())  # id 17 has a colour
        g = C.depth_gray(np.array([[0, 400, 1200]], np.uint16))
        self.assertEqual(g.tolist(), [[0, 255, 30]])
        self.assertEqual(C.resize_nearest(np.arange(16).reshape(4, 4), 2, 2).tolist(), [[0, 2], [8, 10]])


@needs_numpy
@unittest.skipIf(h5py is None, "h5py is not installed in this interpreter")
class Writer(unittest.TestCase):
    def test_stream_then_rename(self):
        with tempfile.TemporaryDirectory() as d:
            tmp, final = os.path.join(d, "s", ".e.h5.tmp.1"), os.path.join(d, "s", "e.h5")
            w = C.SidecarWriter(tmp)
            for k in range(3):
                w.append("cameras/cam_head/depth_mm_u16", np.full((4, 5), k, np.uint16))
            with self.assertRaises(C.SelfCheckError):
                w.append("cameras/cam_head/depth_mm_u16", np.zeros((4, 6), np.uint16))
            w.put("sim_step", np.array([0, 1, 16]), compress=False)
            w.put_text("id_table_json", "[]")
            w.attr("big", "x" * 40000)
            w.attr("none", None)
            w.attr("cams", [{"name": "cam_head"}])
            w.close(final)
            self.assertFalse(os.path.exists(tmp))
            with h5py.File(final, "r") as f:
                ds = f["cameras/cam_head/depth_mm_u16"]
                self.assertEqual(
                    (ds.shape, ds.chunks, ds.compression, ds.shuffle), ((3, 4, 5), (1, 4, 5), "gzip", True)
                )
                self.assertEqual(ds[2].tolist(), [[2] * 5] * 4)
                self.assertEqual(f.attrs["big"], "see dataset meta/big")
                self.assertEqual(f.attrs["none"], "null")
                self.assertEqual(json.loads(f.attrs["cams"]), [{"name": "cam_head"}])


if __name__ == "__main__":
    unittest.main()
