"""evaldet_server.py: XPolicyLab's setup_policy_server.py unchanged, with openpi Policy.infer wrapped from outside.

  <policy env python> evaldet_server.py <XPolicyLab>/setup_policy_server.py --config_path ... --overrides ...

Started with runpy exactly as evalsmoke_server.py does. The wrapper around openpi.policies.policy.Policy.infer:
  EVALDET_NOISE=explicit (default): when the caller passes no noise, noise = PCG64(int.from_bytes(sha256(key)[:16],
    "little")).standard_normal((action_horizon, action_dim), float32) with key
    f"{task}:{task_config}:{seed}:{call_index}:pi05-noise-v1"; the case is read
    from $EVALDET_CASE_FILE (written by evaldet_client.py before each episode) on every call; call_index restarts at 0
    whenever the case (task, task_config, seed, pass, episode) changes. No case file / no `noise` keyword: the call
    raises (the client records an error) and an EVALDET_SRV_FATAL line is printed.
  EVALDET_NOISE=default: official sampling untouched (the JAX policy splits its own key from jax.random.key(0) per call).
Every call appends one JSON line to $EVALDET_INFER_LOG (case, call index, sha256 per input array/string as received by
infer, noise sha256, rng key sha256 before the call, output actions sha256/shape) and prints
`EVALSMOKE_INFER n= infer_ms= wall_ms=` (plus EVALSMOKE_JAXMEM on call 1 and every 25th) as evalsmoke_server.py.
Python 3.9 syntax; nothing imported at module level except the standard library (the self-test imports helpers).
2026-12-11 (round 2 prep): which checkpoint the server actually loads. Before runpy, openpi.models.model.restore_params
and openpi.shared.normalize.load (both modules are already imported by `import openpi.policies.policy`, so no import is
added) are replaced by pass-through wrappers that call the original with the same arguments and return its result
unchanged; after the call they print `EVALDET_SRV_CKPT fn=.. path=.. realpath=..` and append one JSON line to
$EVALDET_CKPT_LOG (unset: line only): fn, path as passed, realpath, for restore_params the SHA-256 of params/_METADATA
(files up to 64 MiB), for normalize.load that of norm_stats.json. evident.py ckpt turns these into the loaded
checkpoint dir and step. A PyTorch checkpoint (model.safetensors, not restore_params) is not seen: no line.
"""
import hashlib
import inspect
import json
import os
import runpy
import sys
import time

NOISE_TAG = "pi05-noise-v1"


def noise_seed(task, task_config, seed, call_index):
    key = "%s:%s:%s:%d:%s" % (task, task_config, int(seed), int(call_index), NOISE_TAG)
    return key, int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "little")


def make_noise(np, task, task_config, seed, call_index, shape):
    key, s = noise_seed(task, task_config, seed, call_index)
    return key, np.random.Generator(np.random.PCG64(s)).standard_normal(tuple(shape), dtype=np.float32)


def sha_arr(np, a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(("%s|%s|" % (a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


def flat_hashes(np, obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k in sorted(obj, key=str):
            out.update(flat_hashes(np, obj[k], "%s/%s" % (prefix, k) if prefix else str(k)))
    elif isinstance(obj, (list, tuple)) and not (obj and all(isinstance(x, (int, float)) for x in obj)):
        for i, v in enumerate(obj):
            out.update(flat_hashes(np, v, "%s[%d]" % (prefix, i)))
    elif isinstance(obj, (str, bytes)):
        b = obj.encode() if isinstance(obj, str) else obj
        out[prefix] = "s:" + hashlib.sha256(b).hexdigest()
    elif obj is None:
        out[prefix] = "none"
    else:
        out[prefix] = sha_arr(np, obj)
    return out


def fatal(msg):
    print("EVALDET_SRV_FATAL " + msg, flush=True)


class Wrapper:
    def __init__(self, policy_cls, np, mode, case_file, log_path, jaxmem=None):
        self.cls, self.np, self.mode, self.case_file, self.log_path = policy_cls, np, mode, case_file, log_path
        self.orig = policy_cls.infer
        self.jaxmem = jaxmem
        self.n = 0
        self.case_id = None
        self.ci = 0
        if mode not in ("explicit", "default"):
            fatal("EVALDET_NOISE must be explicit or default, got %r" % mode)
            raise SystemExit(3)
        if mode == "explicit":
            params = inspect.signature(self.orig).parameters
            if "noise" not in params:
                fatal("Policy.infer has no `noise` parameter: %s" % (list(params),))
                raise SystemExit(3)
            if not case_file:
                fatal("EVALDET_NOISE=explicit needs EVALDET_CASE_FILE")
                raise SystemExit(3)

    def read_case(self):
        if not self.case_file:
            return None
        try:
            with open(self.case_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def install(self):
        w = self

        def infer(policy_self, obs, *args, **kwargs):
            return w.call(policy_self, obs, *args, **kwargs)

        infer.__wrapped__ = self.orig
        self.cls.infer = infer

    def call(self, ps, obs, *args, **kwargs):
        np = self.np
        t0 = time.perf_counter()
        case = self.read_case()
        cid = None if case is None else (case.get("task"), case.get("task_config"), case.get("seed"), case.get("pass"), case.get("episode"))
        if cid != self.case_id:
            self.case_id, self.ci = cid, 0
        ci = self.ci
        rec = {"n": self.n + 1, "case": case, "call": ci, "mode": self.mode, "inputs": flat_hashes(np, obs)}
        rec["rng_sha"] = None
        jax = sys.modules.get("jax")
        if jax is not None and getattr(ps, "_rng", None) is not None:
            try:   # the JAX policy's own key before this call (it is split on every call, noise given or not)
                rec["rng_sha"] = sha_arr(np, np.asarray(jax.random.key_data(ps._rng)))
            except Exception:  # noqa: BLE001
                pass
        if self.mode == "explicit" and kwargs.get("noise") is None and not args:
            if case is None:
                fatal("no readable case file %s at inference %d" % (self.case_file, self.n + 1))
                raise RuntimeError("EVALDET_SRV_FATAL no case file for explicit noise")
            try:
                shape = (int(ps._model.action_horizon), int(ps._model.action_dim))
            except Exception as e:  # noqa: BLE001
                fatal("cannot read the noise shape from the model: %r" % (e,))
                raise
            key, noise = make_noise(np, case["task"], case["task_config"], case["seed"], ci, shape)
            kwargs["noise"] = noise
            rec.update(noise_key=key, noise_shape=list(shape))
        nz = kwargs.get("noise")
        rec["noise_sha"] = None if nz is None else sha_arr(np, nz)
        out = self.orig(ps, obs, *args, **kwargs)
        self.n += 1
        self.ci += 1
        act = np.asarray(out["actions"])
        rec.update(out_sha=sha_arr(np, act), out_shape=list(act.shape), out_dtype=act.dtype.str)
        model_ms = (out.get("policy_timing") or {}).get("infer_ms")
        wall_ms = (time.perf_counter() - t0) * 1000
        rec["wall_ms"] = round(wall_ms, 1)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        print("EVALSMOKE_INFER n=%d infer_ms=%s wall_ms=%.1f" % (self.n, model_ms if model_ms is None else round(model_ms, 1), wall_ms), flush=True)
        if self.jaxmem is not None and (self.n == 1 or self.n % 25 == 0):
            try:
                print("EVALSMOKE_JAXMEM n=%d gib=%s" % (self.n, self.jaxmem()), flush=True)
            except Exception:  # noqa: BLE001
                pass
        return out


def _file_sha(path, limit=64 << 20):
    try:
        if os.path.getsize(path) > limit:
            return "too_big"
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def install_ckpt_hooks(log_path):
    """Pass-through wrappers that record the paths the policy loads (see the module docstring)."""
    import openpi.models.model as _model
    import openpi.shared.normalize as _normalize

    def emit(rec):
        rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print("EVALDET_SRV_CKPT fn=%s path=%s realpath=%s sha256=%s" % (
            rec["fn"], rec["path"], rec["realpath"], rec.get("meta_sha256") or rec.get("norm_stats_sha256")), flush=True)
        if log_path:
            try:
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")
            except OSError as e:
                print("EVALDET_SRV_CKPT_WARN cannot append to %s: %r" % (log_path, e), flush=True)

    hooked = []
    orig_rp = getattr(_model, "restore_params", None)
    if callable(orig_rp):
        def restore_params(params_path, *args, **kwargs):
            out = orig_rp(params_path, *args, **kwargs)
            try:
                p = str(params_path)
                rp = os.path.realpath(p) if not p.startswith("gs://") else p
                emit({"fn": "restore_params", "path": p, "realpath": rp,
                      "meta_sha256": _file_sha(os.path.join(rp, "_METADATA")), "dtype": str(kwargs.get("dtype"))})
            except Exception as e:  # noqa: BLE001  (recording must never break loading)
                print("EVALDET_SRV_CKPT_WARN record restore_params: %r" % (e,), flush=True)
            return out

        restore_params.__wrapped__ = orig_rp
        _model.restore_params = restore_params
        hooked.append("restore_params")
    orig_nl = getattr(_normalize, "load", None)
    if callable(orig_nl):
        def load(directory, *args, **kwargs):
            out = orig_nl(directory, *args, **kwargs)
            try:
                p = str(directory)
                rp = os.path.realpath(p)
                emit({"fn": "normalize.load", "path": p, "realpath": rp,
                      "norm_stats_sha256": _file_sha(os.path.join(rp, "norm_stats.json"))})
            except Exception as e:  # noqa: BLE001
                print("EVALDET_SRV_CKPT_WARN record normalize.load: %r" % (e,), flush=True)
            return out

        load.__wrapped__ = orig_nl
        _normalize.load = load
        hooked.append("normalize.load")
    return hooked


def _jax_memory():
    import jax

    stats = jax.local_devices()[0].memory_stats() or {}
    return {k: round(stats[k] / 2**30, 2) for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit") if k in stats}


def main():
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(script))
    import numpy as np
    import openpi.policies.policy as _policy  # the vendored openpi of the official env

    mode = os.environ.get("EVALDET_NOISE", "explicit")
    w = Wrapper(_policy.Policy, np, mode, os.environ.get("EVALDET_CASE_FILE"), os.environ.get("EVALDET_INFER_LOG"), _jax_memory)
    w.install()
    hooked = install_ckpt_hooks(os.environ.get("EVALDET_CKPT_LOG"))
    print("EVALDET_SRV_START pid=%d script=%s noise=%s openpi=%s infer_params=%s case_file=%s log=%s ckpt_hooks=%s ckpt_log=%s" % (
        os.getpid(), script, mode, os.path.dirname(_policy.__file__), list(inspect.signature(w.orig).parameters),
        os.environ.get("EVALDET_CASE_FILE"), os.environ.get("EVALDET_INFER_LOG"), ",".join(hooked) or "none",
        os.environ.get("EVALDET_CKPT_LOG")), flush=True)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
