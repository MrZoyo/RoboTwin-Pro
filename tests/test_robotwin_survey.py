"""Pure-Python checks of native/survey.py; nothing here imports RoboTwin, sapien or torch."""

import ast
import contextlib
import importlib.util
import io
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "src/robotwin_pro/native/survey.py"


def load():
    spec = importlib.util.spec_from_file_location("robotwin_survey_under_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load()


class Pose:
    def __init__(self, p, q=(1.0, 0.0, 0.0, 0.0)):
        self.p, self.q = list(p), list(q)


class Obj:
    def __init__(self, x, name="obj"):
        self.x, self.name = x, name

    def get_pose(self):
        return Pose([self.x, 0.1, 0.75])

    def get_name(self):
        return self.name


class ArmTag:  # same class name as RoboTwin's envs.utils.action.ArmTag
    def __init__(self, arm):
        self.arm = arm

    def __str__(self):
        return self.arm


def census_row(seed, actors, status="ok", ident=None):
    return {"seed": seed, "kind": "census", "status": status, "actors": actors, "meta": ident or {}}


def expert_row(seed, actors, success, status=None, grasps=None, ident=None):
    status = status or ("success" if success else "fail")
    return {
        "seed": seed,
        "kind": "expert",
        "status": status,
        "success": success,
        "actors": actors,
        "grasps": grasps or [],
        "meta": ident or {},
    }


def actor(slot, modelname, model_id, side):
    return {"slot": slot, "modelname": modelname, "model_id": model_id, "side": side}


class ImportHygiene(unittest.TestCase):
    def test_top_level_imports_are_stdlib(self):
        tree = ast.parse(PATH.read_text(encoding="utf-8"))
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or "").split(".")[0])
        stdlib = getattr(sys, "stdlib_module_names", None)
        if stdlib is not None:
            self.assertTrue(names <= set(stdlib), names - set(stdlib))
        self.assertFalse(names & {"numpy", "yaml", "sapien", "torch", "envs", "collect_data", "robotwin_pro"})

    def test_loading_does_not_import_the_simulator(self):
        code = (
            "import importlib.util, json, sys\n"
            f"spec = importlib.util.spec_from_file_location('s', {str(PATH)!r})\n"
            "spec.loader.exec_module(importlib.util.module_from_spec(spec))\n"
            "print(json.dumps(sorted(n for n in ('sapien', 'envs', 'collect_data', 'torch', 'numpy', 'yaml')"
            " if n in sys.modules)))\n"
        )
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(out.stdout), [])


class Seeds(unittest.TestCase):
    def test_ranges_lists_and_mixes(self):
        self.assertEqual(S.parse_seeds("0:5"), [0, 1, 2, 3, 4])
        self.assertEqual(S.parse_seeds("3,7,19"), [3, 7, 19])
        self.assertEqual(S.parse_seeds("0:3, 10,2,1"), [0, 1, 2, 10])
        for bad in ("", "5:5", "5:2", "-1", "a", ",,"):
            with self.assertRaises(ValueError):
                S.parse_seeds(bad)

    def test_seeds_file_and_resolve(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "seeds.txt")
            with open(p, "w") as f:
                f.write("# chosen by report --select\n4 5,6\n\n10:12  # range\n4\n")
            self.assertEqual(S.read_seeds_file(p), [4, 5, 6, 10, 11])
            self.assertEqual(S.resolve_seeds(None, p), [4, 5, 6, 10, 11])
        with self.assertRaises(ValueError):
            S.resolve_seeds("1", "f")
        with self.assertRaises(ValueError):
            S.resolve_seeds(None, None)


class SideAndWilson(unittest.TestCase):
    def test_side(self):
        self.assertEqual(S.side_of(0.2), "right")
        self.assertEqual(S.side_of(-0.01), "left")
        self.assertEqual(S.side_of(5e-7), "center")
        self.assertIsNone(S.side_of(None))
        self.assertIsNone(S.side_of(float("nan")))

    def test_wilson(self):
        self.assertEqual(S.wilson(0, 0), (None, None))
        lo, hi = S.wilson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=4)
        lo, hi = S.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)
        lo, hi = S.wilson(10, 10)
        self.assertAlmostEqual(lo, 0.7225, places=4)
        self.assertAlmostEqual(hi, 1.0, places=12)


class Jsonable(unittest.TestCase):
    def test_plain_and_duck_typed(self):
        out = S.jsonable(
            {"t": (1, 2.5, None), "s": {3}, 4: float("inf"), "pose": Pose([1, 2, 3]), "a": ArmTag("left")}
        )
        self.assertEqual(out["t"], [1, 2.5, None])
        self.assertEqual(out["s"], [3])
        self.assertEqual(out["4"], "inf")
        self.assertEqual(out["pose"], {"p": [1, 2, 3], "q": [1.0, 0.0, 0.0, 0.0]})
        self.assertEqual(out["a"], "left")
        json.dumps(out)

    def test_numpy(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        out = S.jsonable({"i": np.int64(19), "b": np.bool_(True), "f": np.float32(0.5), "a": np.arange(3)})
        self.assertEqual(out, {"i": 19, "b": True, "f": 0.5, "a": [0, 1, 2]})
        self.assertIs(type(out["i"]), int)
        json.dumps(out)


class Jsonl(unittest.TestCase):
    def test_resume_skips_done_and_redoes_interrupted(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "census.jsonl")
            S.append_jsonl(p, {"seed": 1, "status": "ok"})
            S.append_jsonl(p, {"seed": 2, "status": "interrupted"})
            S.append_jsonl(p, {"seed": 3, "status": "timeout"})
            with open(p, "a") as f:
                f.write('{"seed": 4, "status": "o')  # cut by a hard kill
            rows, bad = S.read_jsonl(p)
            self.assertEqual(bad, 1)
            self.assertEqual(S.done_seeds(rows), {1, 3})
            S.append_jsonl(p, {"seed": 2, "status": "ok"})  # terminates the cut line first
            rows, bad = S.read_jsonl(p)
            self.assertEqual(bad, 1)
            self.assertEqual(S.done_seeds(rows), {1, 2, 3})
            with open(p, "rb") as f:
                self.assertTrue(f.read().endswith(b"\n"))

    def test_latest_row_wins(self):
        rows = [
            {"seed": 1, "status": "error"},
            {"seed": 1, "status": "ok"},
            {"seed": 1, "status": "interrupted"},
        ]
        self.assertEqual(S.latest_by_seed(rows)[1]["status"], "ok")
        self.assertEqual(S.read_jsonl("/nonexistent/x.jsonl"), ([], 0))

    def test_identity_conflicts(self):
        ident = {
            "task": "t",
            "config": "demo_clean",
            "embodiment": None,
            "robotwin_tree": "abc",
            "fix_profile_sha256": None,
        }
        same = {"seed": 0, "meta": dict(ident, utc="x")}
        other = {"seed": 1, "meta": dict(ident, fix_profile_sha256="f00")}
        self.assertEqual(S.identity_conflicts([same], ident), {})
        self.assertEqual(S.identity_conflicts([same, other, other], ident), {"fix_profile_sha256": ["f00"]})


class Report(unittest.TestCase):
    def rows(self):
        b19r, b19l, b3r = (
            actor("bottle", "001_bottle", 19, "right"),
            actor("bottle", "001_bottle", 19, "left"),
            actor("bottle", "001_bottle", 3, "right"),
        )
        census = [
            census_row(0, [b19r]),
            census_row(1, [b3r]),
            census_row(2, [b19l]),
            census_row(3, [b19r]),
            census_row(4, [b3r], status="unstable"),
            census_row(5, [actor("bottle", "001_bottle", 7, "left")]),
        ]
        expert = [
            expert_row(0, [b19r], False, grasps=[{"arm_tag": "right"}]),
            expert_row(3, [b19r], False, status="timeout"),
            expert_row(1, [b3r], True, grasps=[{"arm_tag": "right"}]),
            expert_row(2, [b19l], True, grasps=[{"arm_tag": "left"}]),
            expert_row(2, [b19l], False, status="interrupted"),
        ]
        return census, expert

    def test_cells_and_flags(self):
        census, expert = self.rows()
        rep = S.build_report(census, expert, task="shake_bottle")
        cells = {(c["modelname"], c["model_id"], c["side"]): c for c in rep["cells"]}
        c = cells[("001_bottle", 19, "right")]
        self.assertEqual(c["census_seen"], 2)
        self.assertEqual((c["expert"]["successes"], c["expert"]["attempts"]), (0, 2))
        self.assertEqual(c["expert_timeouts"], 1)
        self.assertIn("zero_success", c["flags"])
        self.assertEqual(c["expert_fail_seeds_first20"], [0, 3])
        self.assertEqual(
            cells[("001_bottle", 19, "left")]["expert"]["successes"], 1
        )  # interrupted row ignored
        self.assertEqual(cells[("001_bottle", 3, "right")]["census_unstable"], 1)
        self.assertIn("untested", cells[("001_bottle", 7, "left")]["flags"])
        self.assertEqual((rep["expert"]["successes"], rep["expert"]["attempts"]), (2, 4))
        sides = {(r["slot"], r["side"]): (r["successes"], r["attempts"]) for r in rep["by_slot_side"]}
        self.assertEqual(sides, {("bottle", "right"): (1, 3), ("bottle", "left"): (1, 1)})
        arms = {r["arm"]: (r["successes"], r["attempts"]) for r in rep["by_first_grasp_arm"]}
        self.assertEqual(arms, {"right": (1, 2), "left": (1, 1), "none": (0, 1)})
        self.assertEqual([(f["model_id"], f["side"]) for f in rep["flagged"]], [(19, "right")])
        self.assertFalse(rep["mixed_identities"])
        md = S.render_markdown(rep)
        self.assertIn("| bottle | 001_bottle | 19 | right | 2 | 0/2", md)
        self.assertIn("zero_success", md)
        json.dumps(rep)

    def test_select(self):
        census, _ = self.rows()
        sel = S.parse_select("modelname=001_bottle, model_id=19")
        self.assertEqual(sel, {"modelname": "001_bottle", "model_id": "19"})
        self.assertEqual(S.select_seeds(census, sel, 10), [0, 2, 3])
        self.assertEqual(S.select_seeds(census, sel, 2), [0, 2])
        self.assertEqual(S.select_seeds(census, S.parse_select("model_id=3"), 10), [1])  # seed 4 unstable
        self.assertEqual(S.select_seeds(census, S.parse_select("model_id=19,side=left"), 10), [2])
        for bad in ("modelname", "colour=red", ""):
            with self.assertRaises(ValueError):
                S.parse_select(bad)

    def test_cli_report_and_select(self):
        census, expert = self.rows()
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "shake_bottle"))
            for name, rows in (("census", census), ("expert", expert)):
                for r in rows:
                    S.append_jsonl(os.path.join(d, "shake_bottle", f"{name}.jsonl"), r)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = S.main(
                    ["report", "--task", "shake_bottle", "--out", d, "--select", "model_id=19", "--k", "2"]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), "0,2")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(S.main(["report", "--task", "shake_bottle", "--out", d]), 0)
            with open(os.path.join(d, "shake_bottle", "report.json")) as f:
                self.assertEqual(json.load(f)["expert"]["attempts"], 4)
            self.assertTrue(os.path.exists(os.path.join(d, "shake_bottle", "report.md")))

    def test_progress_line(self):
        row = {
            "seed": 7,
            "status": "fail",
            "ok": True,
            "success": False,
            "secs": 3.5,
            "error_type": None,
            "failure": {"stage": "plan", "move_i": 2},
            "actors": [actor("bottle", "001_bottle", 19, "right")],
        }
        line = S.progress_line("expert", "shake_bottle", row)
        self.assertTrue(
            line.startswith("SURVEY kind=expert task=shake_bottle seed=7 status=fail ok=1 success=0 ")
        )
        self.assertIn('failure={"stage":"plan","move_i":2}', line)
        self.assertIn("actors=bottle=001_bottle/19@R", line)
        self.assertNotIn("\n", line)


class Recording(unittest.TestCase):
    """The observation hooks with stand-ins for the task module and the task object."""

    def test_creator_wrapper_records_and_passes_through(self):
        def create_actor(scene, pose, modelname, scale=(1, 1, 1), convex=False, is_static=False, model_id=0):
            return Obj(pose, modelname)

        def rand_create_sapien_urdf_obj(scene, modelname, modelid, xlim, ylim):
            return Obj(xlim[0], modelname)

        mod = types.ModuleType("fake_task")
        mod.create_actor = create_actor
        mod.rand_create_sapien_urdf_obj = rand_create_sapien_urdf_obj
        rec = S.Recorder()
        rec.install_creators(mod)
        rec.install_creators(mod)  # idempotent
        self.assertEqual(rec.wrapped, ["create_actor", "rand_create_sapien_urdf_obj"])

        class Env:
            def __init__(self):
                self.plan_success = True

            def load_actors(self):
                self.bottle = mod.create_actor(self, -0.2, modelname="001_bottle", model_id=19)
                self.pair = [mod.create_actor(self, 0.3, "002_bowl")]
                mod.rand_create_sapien_urdf_obj(self, "036_cabinet", 46653, [0.0, 1.0], [0, 1])  # unbound
                self.qpose_tag = 1
                self.arm_tag = ArmTag("left")

            def grasp_actor(self, actor, arm_tag, pre_grasp_dis=0.1):
                return arm_tag, []

            def move(self, a, b=None):
                self.plan_success = False
                return False

        env = Env()
        rec.install_instance(env)
        state = random.getstate()
        rec.begin_seed()
        env.load_actors()
        self.assertEqual(random.getstate(), state)
        actors = rec.actors(env)
        self.assertEqual(
            [(a["slot"], a["modelname"], a["model_id"], a["side"]) for a in actors],
            [
                ("bottle", "001_bottle", 19, "left"),
                ("pair[0]", "002_bowl", 0, "right"),
                (None, "036_cabinet", 46653, "center"),
            ],
        )
        self.assertEqual(actors[0]["pose"][:3], [-0.2, 0.1, 0.75])
        markers = rec.markers(env)
        self.assertEqual(markers["qpose_tag"], 1)
        self.assertEqual(markers["arm_tag"], "left")
        self.assertNotIn("bottle", markers)
        self.assertEqual(S.arm_tags(env), {"arm_tag": "left"})
        out = env.grasp_actor(env.bottle, arm_tag=ArmTag("left"))
        self.assertEqual(out[1], [])
        self.assertFalse(env.move(out))
        g = rec.grasps(actors)
        self.assertEqual(len(g), 1)
        self.assertEqual(
            (g[0]["slot"], g[0]["model_id"], g[0]["arm_tag"], g[0]["empty"]), ("bottle", 19, "left", True)
        )
        fp = S.failure_point(rec.events, "check", None, False, None)
        self.assertEqual((fp["stage"], fp["move_i"], fp["after"]["ev"]), ("plan", 1, "grasp_actor"))
        rec.end_seed()
        self.assertEqual(rec.created, [])

    def test_primitive_exception_is_recorded_and_reraised(self):
        class Env:
            plan_success = True

            def load_actors(self):
                pass

            def place_actor(self, actor, arm_tag, target_pose):
                raise AssertionError("target_pose cannot be None for move action.")

        env, rec = Env(), S.Recorder()
        rec.install_instance(env)
        with self.assertRaises(AssertionError):
            env.place_actor(Obj(0.1), ArmTag("right"), None)
        self.assertIn("AssertionError", rec.events[0]["raised"])
        fp = S.failure_point(rec.events, "play_once", "AssertionError", None, None)
        self.assertEqual(fp["at"], {"i": 0, "ev": "place_actor", "arm": "right"})
        self.assertEqual(S.failure_point([], "check", None, True, False), {"stage": "check"})
        self.assertIsNone(S.failure_point([], "check", None, True, True))

    def test_describe_actions(self):
        class Action:
            def __init__(self, action, target_pose=None):
                self.action, self.target_pose = action, target_pose

        self.assertEqual(S._describe_actions(None), {"returned_none": True, "empty": True})
        d = S._describe_actions((ArmTag("left"), [Action("move", None), Action("gripper")]))
        self.assertEqual(
            d, {"returned_none": False, "empty": False, "n_actions": 2, "target_pose_none": True}
        )
        self.assertEqual(S._describe_actions((None, []))["returned_none"], True)


class SimMainWithoutSimulator(unittest.TestCase):
    def test_nothing_to_do_and_identity_refusal(self):
        cwd = os.getcwd()
        saved = {s: signal.getsignal(s) for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)}
        try:
            with tempfile.TemporaryDirectory() as d:
                out = os.path.join(d, "out")
                os.makedirs(os.path.join(out, "t"))
                p = os.path.join(out, "t", "census.jsonl")
                ident = {
                    "task": "t",
                    "config": "demo_clean",
                    "embodiment": None,
                    "robotwin_tree": None,
                    "fix_profile_sha256": None,
                }
                os.environ.pop("MP_ROBOTWIN_FIX_PROFILE", None)
                for s in (0, 1):
                    S.append_jsonl(p, {"seed": s, "status": "ok", "meta": ident})
                argv = ["census", "--task", "t", "--out", out, "--seeds", "0:2", "--robotwin-root", d]
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(S.main(argv), 0)
                self.assertIn(
                    "SURVEY_DONE kind=census task=t tried=0 skipped_existing=2 reason=finished",
                    buf.getvalue(),
                )
                S.append_jsonl(p, {"seed": 2, "status": "ok", "meta": dict(ident, config="other")})
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(S.main(argv), 2)
                self.assertIn("SURVEY_FATAL", buf.getvalue())
                self.assertIn("reason=fatal", buf.getvalue())
        finally:
            os.chdir(cwd)
            for s, h in saved.items():
                signal.signal(s, h)


class FakeUnStableError(Exception):
    pass


class HealthEnv:
    """setup_demo raises for the seeds in `broken` (as a process whose planner never got built)."""

    def __init__(self, broken=()):
        self.broken = set(broken)
        self.calls = []

    def setup_demo(self, now_ep_num, seed, **args):
        self.calls.append(seed)
        if seed in self.broken:
            raise AttributeError("'Robot' object has no attribute 'left_planner'")

    def close_env(self, clear_cache=False):
        pass


class WorkerHealth(unittest.TestCase):
    """Two setup errors in a row stop the run and leave both seeds unwritten (they are redone on resume)."""

    def setUp(self):
        self.cwd = os.getcwd()
        self.saved = {s: signal.getsignal(s) for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)}
        self.build = S.build_env
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "out")
        os.environ.pop("MP_ROBOTWIN_FIX_PROFILE", None)

    def tearDown(self):
        S.build_env = self.build
        os.chdir(self.cwd)
        for s, h in self.saved.items():
            signal.signal(s, h)
        self.tmp.cleanup()

    def run_census(self, env, seeds="0:4"):
        cd = types.SimpleNamespace(UnStableError=FakeUnStableError)
        S.build_env = lambda task, config, embodiment, render_test: (cd, env, {}, S.Recorder(), None)
        argv = [
            "census",
            "--task",
            "t",
            "--out",
            self.out,
            "--seeds",
            seeds,
            "--robotwin-root",
            self.tmp.name,
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = S.main(argv)
        rows, _ = S.read_jsonl(os.path.join(self.out, "t", "census.jsonl"))
        return rc, buf.getvalue(), {r["seed"]: r for r in rows}

    def test_single_setup_error_is_written_and_the_run_goes_on(self):
        rc, out, rows = self.run_census(HealthEnv(broken={1}))
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(rows), [0, 1, 2, 3])
        self.assertEqual((rows[1]["status"], rows[1]["stage"]), ("error", "setup"))
        self.assertTrue(S.is_setup_error(rows[1]))
        self.assertNotIn("unhealthy", out)
        self.assertEqual(out.count("SURVEY kind=census"), 4)  # progress lines keep their format

    def test_curobo_state_is_logged_and_kept_out_of_the_identity(self):
        rc, out, rows = self.run_census(HealthEnv(), seeds="0:1")
        self.assertEqual(rc, 0)
        self.assertIn("SURVEY_CUROBO task=t state=null", out)
        self.assertIsNone(rows[0]["meta"]["curobo"])
        self.assertNotIn("curobo", S.IDENTITY_KEYS)
        state = {"p02": True, "package": "/o/src/curobo", "overlay": "/o", "applied_tree": "t"}
        state["marker_sha256"] = "s"
        self.assertEqual(S.curobo_state(types.SimpleNamespace(curobo_state=lambda: state)), state)
        self.assertIsNone(S.curobo_state(types.SimpleNamespace()))  # tree without P02
        self.assertIsNone(S.curobo_state({"import_error": "x"}))

        def broken():
            raise RuntimeError("overlay")

        self.assertIn("RuntimeError", S.curobo_state(types.SimpleNamespace(curobo_state=broken))["error"])

    def test_last_seed_setup_error_is_written_at_the_end(self):
        rc, _, rows = self.run_census(HealthEnv(broken={3}))
        self.assertEqual(rc, 0)
        self.assertEqual(rows[3]["status"], "error")

    def test_two_in_a_row_stop_with_exit_3_and_are_redone(self):
        env = HealthEnv(broken={1, 2})
        rc, out, rows = self.run_census(env)
        self.assertEqual(rc, 3)
        self.assertEqual(env.calls, [0, 1, 2])  # seed 3 is not tried
        self.assertEqual(sorted(rows), [0])  # neither failed row is in the JSONL
        self.assertIn("SURVEY_FATAL worker unhealthy: 2 consecutive setup errors (AttributeError:", out)
        self.assertIn("seeds=1,2", out)
        self.assertIn("reason=unhealthy", out)
        env2 = HealthEnv()
        rc, out, rows = self.run_census(env2)
        self.assertEqual(rc, 0)
        self.assertEqual(env2.calls, [1, 2, 3])
        self.assertEqual(sorted(rows), [0, 1, 2, 3])
        self.assertTrue(all(r["status"] == "ok" for r in rows.values()))

    def test_unstable_is_not_a_setup_error(self):
        class UnstableEnv(HealthEnv):
            def setup_demo(self, now_ep_num, seed, **args):
                self.calls.append(seed)
                raise FakeUnStableError("objects unstable")

        rc, out, rows = self.run_census(UnstableEnv())
        self.assertEqual(rc, 0)
        self.assertEqual([rows[s]["status"] for s in range(4)], ["unstable"] * 4)


class ShardHelpers(unittest.TestCase):
    def test_plan_and_index(self):
        self.assertEqual(S.plan_shards([5, 0, 3, 9, 4], 4, 0), {0: [0, 3], 1: [4, 5], 2: [9]})
        self.assertEqual(S.plan_shards(range(10, 16), 3, 10), {0: [10, 11, 12], 1: [13, 14, 15]})
        self.assertEqual(S.plan_shards([7], 5, 2), {1: [7]})
        for bad in ((0, 0), (2, -1)):
            with self.assertRaises(ValueError):
                S.plan_shards([1], *bad)
        with self.assertRaises(ValueError):  # below the base
            S.plan_shards([1, 5], 4, 2)

    def test_pick_and_mismatch(self):
        plan = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
        done = {0: [{"seed": 0}, {"seed": 1}]}
        self.assertEqual(S.pick_shard(plan, done, {}, {}), (1, None))
        self.assertEqual(S.pick_shard(plan, done, {1: {}}, {}), (2, None))
        self.assertEqual(S.pick_shard(plan, done, {1: {}, 2: {}}, {}), (None, "claimed"))
        self.assertEqual(S.pick_shard(plan, done, {}, {1: 3}), (2, None))  # 1 is blocked
        self.assertEqual(S.pick_shard(plan, done, {2: {}}, {1: 3}), (None, "blocked"))
        self.assertEqual(S.pick_shard(plan, done, {}, {1: 3}, want=1), (1, None))  # explicit ignores the cap
        self.assertEqual(S.pick_shard(plan, done, {}, {}, want=0), (None, "done"))
        self.assertEqual(S.pick_shard(plan, done, {}, {}, want=7), (None, "not_planned"))
        full = {i: [{"seed": s} for s in v] for i, v in plan.items()}
        self.assertEqual(S.pick_shard(plan, full, {}, {}), (None, "done"))
        self.assertEqual(S.shard_mismatches(plan, done, {}), {})
        self.assertEqual(S.shard_mismatches({0: [0]}, done, {}), {0: {"committed": [0, 1], "requested": [0]}})
        self.assertEqual(
            S.shard_mismatches({1: [3]}, {}, {1: {"seeds": [2, 3]}}),
            {1: {"claimed": [2, 3], "requested": [3]}},
        )
        self.assertEqual(
            [S.rollback_reason(rc) for rc in (143, 130, 124, 6, 3, 2, 1, 139)],
            ["sigterm", "sigint", "timeout", "budget", "unhealthy", "fatal", "crash", "crash"],
        )


def fake_generator(calls=None, seen=("put {A} on the left", "place {A}"), unseen=("move {A}",), draw=False):
    def generate_episode_descriptions(task_name, episodes, max_descriptions=1000000, seed=None):
        if calls is not None:
            calls.append((task_name, episodes, max_descriptions, seed))
        if draw:
            random.random()  # a generator that touches the global RNG must not shift later seeds
        return [{"seen": list(seen), "unseen": list(unseen)}]

    return generate_episode_descriptions


class Instructions(unittest.TestCase):
    def test_sim_py_convention(self):
        calls = []
        info = {"info": {"{A}": "001_bottle/base0", "{a}": "left"}}
        out = S.episode_instruction(fake_generator(calls), "t", info, 17)
        self.assertEqual(calls, [("t", [info["info"]], 1, 17)])
        self.assertEqual(
            out["instruction"],
            random.Random("17:select").choice(["put {A} on the left", "place {A}"]),
        )
        self.assertEqual(out["instruction_unseen"], "move {A}")
        self.assertEqual(out["instruction_meta"]["n_seen"], 2)
        self.assertIsNone(out["instruction_meta"]["missing"])

    def test_missing_is_never_the_task_name(self):
        out = S.episode_instruction(fake_generator(seen=(), unseen=()), "beat_block_hammer", {"info": {}}, 3)
        self.assertEqual((out["instruction"], out["instruction_unseen"]), (None, None))
        self.assertEqual(out["instruction_meta"]["missing"], "no seen candidate")
        out = S.episode_instruction(fake_generator(), "t", None, 3)
        self.assertEqual(out["instruction_meta"]["missing"], "play_once returned no info")
        out = S.episode_instruction(fake_generator(seen=("  ",)), "t", {"info": {}}, 3)
        self.assertIsNone(out["instruction"])

        def broken(*a, **k):
            raise KeyError("{B}")

        out = S.episode_instruction(broken, "t", {"info": {}}, 3)
        self.assertEqual(out["instruction_meta"]["missing"], "generator raised")
        self.assertIn("KeyError", out["instruction_meta"]["error"])

    def test_generator_from_collect_data_namespace(self):
        gen = fake_generator()
        fn, meta = S.instruction_generator(types.SimpleNamespace(generate_episode_descriptions=gen), "/x")
        self.assertIs(fn, gen)
        self.assertEqual(meta["module"], __name__)


class ExpertEnv(HealthEnv):
    """play_once gives info; seeds in `fail` fail check_success; setup_demo of `term_at` sends SIGTERM."""

    def __init__(self, broken=(), fail=(), term_at=None):
        super().__init__(broken)
        self.fail, self.term_at = set(fail), term_at
        self.plan_success = True
        self.seed = None

    def setup_demo(self, now_ep_num, seed, **args):
        self.seed = seed
        if seed == self.term_at:
            S._on_term(signal.SIGTERM, None)
        super().setup_demo(now_ep_num, seed, **args)

    def play_once(self):
        return {"info": {"{A}": f"obj/base{self.seed}"}}

    def check_success(self):
        return self.seed not in self.fail


class ShardRuns(unittest.TestCase):
    """prepare / shard processes / release / report with the simulator replaced by stand-ins."""

    def setUp(self):
        self.cwd = os.getcwd()
        self.saved = {s: signal.getsignal(s) for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)}
        self.build, self.gen = S.build_env, S.instruction_generator
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "out")
        os.environ.pop("MP_ROBOTWIN_FIX_PROFILE", None)
        S.STATE.update(pending=None, in_seed=False)

    def tearDown(self):
        S.build_env, S.instruction_generator = self.build, self.gen
        S.STATE.update(pending=None, in_seed=False)
        os.chdir(self.cwd)
        for s, h in self.saved.items():
            signal.signal(s, h)
        self.tmp.cleanup()

    def call(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = S.main(argv)
        return rc, buf.getvalue()

    def prepare(self, kind="census", size=4, base=0, job="j1"):
        return self.call(
            ["prepare", "--kind", kind, "--task", "t", "--out", self.out, "--shard-size", str(size)]
            + ["--shard-base", str(base), "--job", job, "--robotwin-root", self.tmp.name]
        )

    def shard(self, env, kind="census", seeds="0:8", size=4, base=0, job="j1", worker=0, extra=()):
        cd = types.SimpleNamespace(UnStableError=FakeUnStableError)
        S.build_env = lambda task, config, embodiment, render_test: (cd, env, {}, S.Recorder(), None)
        argv = [kind, "--task", "t", "--out", self.out, "--seeds", seeds, "--robotwin-root", self.tmp.name]
        argv += ["--shard-size", str(size), "--shard-base", str(base), "--job", job, "--worker", str(worker)]
        return self.call(argv + list(extra))

    def sh(self, kind="census"):
        return S.Shards(os.path.join(self.out, "t"), kind)

    def test_shards_commit_one_per_process_and_report_merges(self):
        self.assertEqual(self.prepare()[0], 0)
        env = HealthEnv()
        rc, out = self.shard(env)
        self.assertEqual(rc, 0)
        self.assertEqual(env.calls, [0, 1, 2, 3])  # exactly one shard, ascending
        self.assertIn("SURVEY_SHARD_START kind=census task=t shard=0 seeds=0..3 n=4", out)
        self.assertIn("SURVEY_SHARD_COMMIT kind=census task=t shard=0 rows=4", out)
        self.assertIn("reason=finished shard=0 shard_size=4 shard_base=0 committed=1", out)
        env2 = HealthEnv()
        rc, out = self.shard(env2, worker=1)
        self.assertEqual((rc, env2.calls), (0, [4, 5, 6, 7]))
        rc, out = self.shard(HealthEnv())
        self.assertEqual(rc, S.EXIT_NO_SHARD)
        self.assertIn("SURVEY_SHARD_NONE kind=census task=t why=done planned=2 committed=2", out)
        done = self.sh().done()
        rows = done[1]
        self.assertEqual(
            [(r["seed"], r["shard_index"], r["shard_pos"], r["shard_size"], r["shard_base"]) for r in rows],
            [(4, 1, 0, 4, 0), (5, 1, 1, 4, 0), (6, 1, 2, 4, 0), (7, 1, 3, 4, 0)],
        )
        self.assertEqual((rows[0]["meta"]["shard_size"], rows[0]["shard_attempt"]), (4, 1))
        self.assertFalse(os.path.exists(os.path.join(self.out, "t", "census.jsonl")))
        rc, out = self.call(["report", "--task", "t", "--out", self.out])
        self.assertEqual(rc, 0)
        self.assertIn("census_shards=2 expert_shards=-", out)
        merged, _ = S.read_jsonl(os.path.join(self.out, "t", "census.jsonl"))
        self.assertEqual([r["seed"] for r in merged], list(range(8)))
        self.assertEqual(self.prepare()[0], 0)  # the merged rows have the shard identity

    def test_identity_and_seed_list_are_refused(self):
        self.prepare()
        self.assertEqual(self.prepare(size=5)[0], 2)
        rc, out = self.shard(HealthEnv(), base=1)
        self.assertEqual(rc, 2)
        self.assertIn("SURVEY_FATAL identity differs", out)
        self.shard(HealthEnv())  # shard 0 = 0..3 committed
        rc, out = self.shard(HealthEnv(), seeds="0:2")
        self.assertEqual(rc, 2)
        self.assertIn("another seed list", out)
        # without shards on a sharded directory, and shards on a plain JSONL: refused, even with --allow-mixed
        argv = [
            "census",
            "--task",
            "t",
            "--out",
            self.out,
            "--seeds",
            "0:2",
            "--robotwin-root",
            self.tmp.name,
        ]
        S.build_env = lambda *a: (types.SimpleNamespace(), HealthEnv(), {}, S.Recorder(), None)
        rc, out = self.call(argv)
        self.assertEqual(rc, 2)
        self.assertIn("holds fixed shards", out)
        plain = os.path.join(self.tmp.name, "plain")
        os.makedirs(os.path.join(plain, "t"))
        S.append_jsonl(
            os.path.join(plain, "t", "census.jsonl"), {"seed": 0, "status": "ok", "meta": {"task": "t"}}
        )
        self.out = plain
        self.assertEqual(self.prepare()[0], 2)
        rc, out = self.shard(HealthEnv(), extra=["--allow-mixed"])
        self.assertEqual(rc, 2)

    def test_unhealthy_shard_rolls_back_and_is_redone_from_its_first_seed(self):
        self.prepare()
        rc, out = self.shard(HealthEnv(broken={1, 2}))
        self.assertEqual(rc, 3)
        self.assertIn("(shard 0 rolled back; redone from its first seed)", out)
        self.assertIn("SURVEY_SHARD_ROLLBACK kind=census task=t shard=0 reason=unhealthy", out)
        sh = self.sh()
        self.assertEqual((sh.done(), sh.claims()), ({}, {}))
        stale = os.path.join(sh.root, "stale", "j1-shard0-a1-unhealthy")
        self.assertEqual(sorted(os.listdir(stale)), ["0.jsonl", "claim-0"])
        self.assertEqual([r["seed"] for r in S.read_jsonl(os.path.join(stale, "0.jsonl"))[0]], [0])
        self.assertEqual(sh.failures(0), 1)
        env = HealthEnv()
        rc, out = self.shard(env, job="j2")
        self.assertEqual((rc, env.calls), (0, [0, 1, 2, 3]))
        self.assertEqual({r["shard_attempt"] for r in sh.done()[0]}, {2})

    def test_sigterm_mid_shard_rolls_back(self):
        self.prepare()
        rc, out = self.shard(HealthEnv(), extra=())  # shard 0 committed
        env = ExpertEnv(term_at=6)
        rc, out = self.shard(env)
        self.assertEqual(rc, 143)
        self.assertIn("reason=sigterm shard=1 shard_size=4 shard_base=0 committed=0", out)
        sh = self.sh()
        self.assertEqual(sorted(sh.done()), [0])
        self.assertEqual(sh.failures(1), 0)  # a preemption does not count against the shard
        S.STATE.update(pending=None, in_seed=False)
        env = HealthEnv()
        rc, _ = self.shard(env, job="j2")
        self.assertEqual((rc, env.calls), (0, [4, 5, 6, 7]))

    def test_budget_rolls_back_with_exit_6(self):
        self.prepare()
        rc, out = self.shard(HealthEnv(), extra=["--max-seconds", "1e-9"])
        self.assertEqual(rc, S.EXIT_BUDGET)
        self.assertIn("reason=budget", out)
        self.assertEqual(self.sh().claims(), {})

    def test_prepare_and_release_roll_back_dead_processes(self):
        self.prepare()
        sh = self.sh()
        self.assertTrue(sh.claim(0, {"job": "j1", "worker": 0, "seeds": [0, 1, 2, 3], "attempt": 1}))
        S.append_jsonl(sh.part(0), {"seed": 0, "status": "ok"})
        self.assertTrue(sh.claim(1, {"job": "j1", "worker": 1, "seeds": [4, 5, 6, 7], "attempt": 1}))
        rc, out = self.call(
            ["release", "--kind", "census", "--task", "t", "--out", self.out, "--job", "j1", "--worker", "0"]
            + ["--rc", "139"]
        )
        self.assertIn(
            "SURVEY_SHARD_RELEASE kind=census task=t job=j1 worker=0 rc=139 reason=crash shards=[0]", out
        )
        self.assertEqual(sorted(sh.claims()), [1])
        self.assertEqual(sh.failures(0), 1)
        rc, out = self.prepare(job="j2")
        self.assertIn("rolled_back=[1]", out)
        self.assertEqual(sh.claims(), {})
        self.assertEqual(sh.failures(1), 0)
        for _ in range(2):  # three crashes block the shard for --shard next
            sh.claim(0, {"job": "j3", "worker": 0, "seeds": [0, 1, 2, 3]})
            sh.rollback(0, "crash", "j3")
        rc, out = self.shard(HealthEnv(), seeds="0:4")
        self.assertEqual(rc, S.EXIT_NO_SHARD)
        self.assertIn("why=blocked", out)
        rc, out = self.prepare(job="j4")
        self.assertIn("blocked=[0]", out)

    def test_expert_shard_records_instructions_without_touching_the_rng(self):
        self.prepare(kind="expert")
        calls = []
        S.instruction_generator = lambda cd, root: (fake_generator(calls, draw=True), {"module": "fake"})
        env = ExpertEnv(fail={2})
        state = random.getstate()
        rc, out = self.shard(env, kind="expert")
        self.assertEqual(rc, 0)
        self.assertEqual(random.getstate(), state)
        self.assertEqual([c[3] for c in calls], [0, 1, 3])  # successes only
        rows = {r["seed"]: r for r in self.sh("expert").done()[0]}
        for s in (0, 1, 3):
            want = random.Random(f"{s}:select").choice(["put {A} on the left", "place {A}"])
            self.assertEqual((rows[s]["instruction"], rows[s]["instruction_unseen"]), (want, "move {A}"))
            self.assertEqual(rows[s]["info"], {"info": {"{A}": f"obj/base{s}"}})
        self.assertNotIn("instruction", rows[2])
        self.assertEqual(rows[0]["meta"]["instruction_generator"], {"module": "fake"})
        self.assertEqual(out.count("SURVEY_INSTR task=t seed="), 3)
        self.assertIn("instr_missing=0", out)
        rc, out = self.call(["report", "--task", "t", "--out", self.out])
        self.assertIn("instr=3/3 instr_missing=0", out)
        S.instruction_generator = lambda cd, root: (None, {"error": "ImportError"})
        rc, out = self.shard(ExpertEnv(), kind="expert")
        self.assertEqual(rc, 2)
        self.assertIn("SURVEY_SHARD_ROLLBACK kind=expert task=t shard=1 reason=fatal", out)

    def test_stop_after_n_success_is_refused(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            S.main(
                ["expert", "--task", "t", "--out", self.out, "--seeds", "0:4", "--shard-size", "2"]
                + ["--stop-after-n-success", "1"]
            )


if __name__ == "__main__":
    unittest.main()
