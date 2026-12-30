"""Supply frozen Pro scene descriptions to X14 for one serial rollout entry."""

import hashlib
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

FIX = "X14-plus-language-templated"
VERSION = "selfbuilt-610d43f-revised-v1"
OVERLAY = Path(__file__).with_name("pro_language_pool.json")
OVERLAY_SHA256 = "15e61912a33b6a7a607ac84501bb4acb4ffbab7d0cd9e1fb7cf470fbd971d25b"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(f"X14: {message}")


def _pool(plus, task):
    raw = OVERLAY.read_bytes()
    _check(_sha(raw) == OVERLAY_SHA256, "instruction overlay digest mismatch")
    pool = json.loads(raw)
    _check(pool["version"] == VERSION, "unexpected overlay version")
    version, digest, entries = plus.templated_pool(task)
    changes = pool["tasks"][task]
    _check(
        version == pool["source_version"] and digest == changes["source_file_sha256"] and len(entries) == 50,
        "unexpected source pool",
    )
    texts = list(entries)
    for index, template in changes["replace"].items():
        texts[int(index)] = template
    revised = _sha(json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode())
    _check(revised == changes["file_sha256"], "revised task digest mismatch")
    return changes, texts


def _scene(task, entry, changes):
    info = entry.get("info")
    _check(isinstance(info, dict), "the frozen list must supply entry.info")
    _check(all(re.fullmatch(r"\{[a-zA-Z]\}", key) for key in info), "invalid placeholder")
    keys = "".join(sorted(key[1] for key in info))
    _check(keys in changes["signatures"], f"invalid frozen scene keys for {task}")
    for key, value in info.items():
        _check(isinstance(value, str) and value.strip(), "empty scene value")
        if key[1].islower():
            allowed = ("left", "right", "dual") if task == "place_bread_basket" else ("left", "right")
            _check(value in allowed, "invalid arm")
        elif key[1] in changes["objects"]:
            _check(re.fullmatch(r"[a-zA-Z0-9_-]+/base[0-9]+", value), "invalid object path")
        else:
            _check(re.fullmatch(r"[a-zA-Z ]+", value), "invalid literal")
    return info


@contextmanager
def frozen_language(off, env, task, entry):
    """For X14 only. Keep the frozen client, list and original instruction metadata intact."""
    original = entry["instruction"]
    seed = entry["seed"]
    setter = env.set_instruction
    prepare = off.prepare_policy_case
    issued = None

    def assign(instruction=None):
        nonlocal issued
        _check(
            issued is None and instruction == original,
            "unexpected original instruction",
        )
        plus = sys.modules["envs._mp_plus"]
        episode = plus.current()
        _check(
            episode.on(FIX) and (episode.task, episode.seed) == (task, seed),
            "wrong episode",
        )
        changes, texts = _pool(plus, task)
        scene = _scene(task, entry, changes)
        _check(
            not env.info.get("info") or env.info["info"] == scene,
            "conflicting scene information",
        )

        def revised(name):
            _check(name == task, "pool belongs to a different task")
            return VERSION, changes["file_sha256"], texts

        # The normal X14 hook still filters, chooses and fills. No play_once, reseeding or new RNG.
        with (
            patch.dict(env.info, info=scene),
            patch.object(plus, "templated_pool", revised),
        ):
            setter(instruction=instruction)
        rec = episode.record[FIX]
        actual = env.get_instruction()
        _check(
            rec["filled"] is True
            and rec["scene_info"] == scene
            and rec["original"] == original
            and rec["instruction"] == actual
            and actual.strip()
            and actual.strip().casefold() != original.strip().casefold()
            and not re.search(r"[{}<>]|\bthe\s+the\b", actual, re.I),
            "unfilled, unchanged or malformed prompt",
        )
        plus.note(
            FIX,
            scene_info_source="frozen_list",
            source_file_sha256=changes["source_file_sha256"],
            overlay_sha256=OVERLAY_SHA256,
            overlay_file=OVERLAY.name,
        )
        issued = actual

    def prepare_case(client, name, number, instruction, *rest, **kwargs):
        _check(
            issued is not None and (name, number, instruction) == (task, seed, original),
            "policy case differs from the frozen entry",
        )
        return prepare(client, name, number, issued, *rest, **kwargs)

    with (
        patch.object(env, "set_instruction", assign),
        patch.object(off, "prepare_policy_case", prepare_case),
    ):
        yield
