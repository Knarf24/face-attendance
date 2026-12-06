"""Offline tests for attendance.py and register.py, with made-up face fingerprints.
Run: python tests/test_register.py  (or python -m pytest tests)"""
import csv
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import attendance  # noqa: E402
import register  # noqa: E402
from attendance import Face  # noqa: E402

rng = np.random.default_rng(7)


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def person():
    """A random 'fingerprint' for a made-up person."""
    return unit(rng.normal(size=128))


def photo_of(p, noise=0.15):
    """Another photo of the same person: close to their fingerprint, not identical."""
    return unit(p + noise * rng.normal(size=128) / np.sqrt(128) * 4)


def face(emb, x=0):
    return Face((x, 0, 40, 40), 0.9, emb)


class FakeEngine:
    """Stands in for the face models: returns the faces the test puts in .faces."""

    def __init__(self):
        self.faces = []

    def analyse(self, rgb):
        return list(self.faces)


def fresh():
    register.clear_all()
    register.engine = FakeEngine()
    return register.engine


def blank(w=64, h=48):
    return bytes(w * h * 4), w, h


# ---- attendance.py ---------------------------------------------------------------
def test_match_pairs_each_face_with_one_student():
    alice, bob = person(), person()
    roster = {"a": np.stack([alice]), "b": np.stack([bob])}
    faces = [face(photo_of(bob)), face(photo_of(alice)), face(person())]
    result = attendance.match(faces, roster)
    assert [sid for sid, _ in result] == ["b", "a", None]
    assert result[0][1] > attendance.MATCH_THRESHOLD and result[2][1] < attendance.MATCH_THRESHOLD


def test_match_never_gives_one_student_to_two_faces():
    alice = person()
    roster = {"a": np.stack([alice])}
    close, closer = photo_of(alice, 0.3), photo_of(alice, 0.05)
    result = attendance.match([face(close), face(closer)], roster)
    assert [sid for sid, _ in result] == [None, "a"]


def test_match_empty_inputs():
    assert attendance.match([], {"a": np.stack([person()])}) == []
    assert attendance.match([face(person())], {}) == [(None, 0.0)]


def test_cluster_groups_photos_of_the_same_person_biggest_first():
    alice, bob, carol = person(), person(), person()
    E = np.stack([photo_of(bob), photo_of(alice), photo_of(alice), photo_of(carol), photo_of(alice), photo_of(bob)])
    labels = attendance.cluster(E)
    assert labels == [1, 0, 0, 2, 0, 1]
    assert attendance.cluster(E, min_size=2) == [1, 0, 0, -1, 0, 1]
    assert attendance.cluster(np.zeros((0, 128), np.float32)) == []


def test_real_models_load_and_find_no_face_in_a_blank_photo():
    engine = attendance.FaceEngine()
    assert engine.analyse(np.full((240, 320, 3), 128, np.uint8)) == []


# ---- register.py -----------------------------------------------------------------
def test_scan_enroll_and_mark_present():
    eng = fresh()
    alice, bob = person(), person()
    eng.faces = [face(alice, 0), face(bob, 50)]
    _, info = register.scan(*blank())
    info = json.loads(info)
    assert info["count"] == 2 and all(f["id"] is None for f in info["faces"])
    register.enroll(0, "  Alice   Moyo ")
    register.enroll(1, "Bob")
    eng.faces = [face(photo_of(bob), 0), face(person(), 50)]
    _, info = register.scan(*blank())
    names = [f["name"] for f in json.loads(info)["faces"]]
    assert names == ["Bob", None]
    out = json.loads(register.mark_present("2026-12-01"))
    assert out["newly"] == ["Bob"] and out["present"] == 1
    # Marking again the same day adds nobody new.
    assert json.loads(register.mark_present("2026-12-01"))["newly"] == []
    rows = {r["name"]: r for r in json.loads(register.summary())["students"]}
    assert rows["Alice Moyo"]["attended"] == 0 and rows["Bob"]["attended"] == 1 and rows["Bob"]["rate"] == 100


def test_enroll_same_name_adds_photos_up_to_the_limit():
    eng = fresh()
    alice = person()
    for _ in range(register.MAX_PHOTOS_PER_STUDENT + 3):
        eng.faces = [face(photo_of(alice))]
        register.scan(*blank())
        register.enroll(0, "alice" if _ % 2 else "Alice")
    (row,) = json.loads(register.summary())["students"]
    assert row["photos"] == register.MAX_PHOTOS_PER_STUDENT
    try:
        register.enroll(0, "   ")
    except ValueError:
        pass
    else:
        raise AssertionError("an empty name must be refused")


def test_manual_ticks_rename_remove():
    eng = fresh()
    eng.faces = [face(person())]
    register.scan(*blank())
    sid = json.loads(register.enroll(0, "Thandi"))["students"][0]["id"]
    register.set_present("2026-12-02", sid, True)
    row = json.loads(register.summary())["students"][0]
    assert row["days"]["2026-12-02"].endswith("(manual)")
    register.set_present("2026-12-02", sid, False)
    assert json.loads(register.summary())["students"][0]["days"]["2026-12-02"] is None
    register.rename_student(sid, " Thandi  N ")
    assert json.loads(register.summary())["students"][0]["name"] == "Thandi N"
    register.set_present("2026-12-03", sid, True)
    register.remove_student(sid)
    assert json.loads(register.summary())["students"] == [] and register.register["2026-12-03"] == {}


def test_save_and_load_state():
    eng = fresh()
    eng.faces = [face(person())]
    register.scan(*blank())
    register.enroll(0, "Lindiwe")
    sid = json.loads(register.summary())["students"][0]["id"]
    register.set_present("2026-12-04", sid, True)
    saved = register.export_state()
    register.clear_all()
    assert json.loads(register.summary())["students"] == []
    restored = json.loads(register.import_state(saved))
    assert restored["students"][0]["name"] == "Lindiwe" and restored["dates"] == ["2026-12-04"]
    assert json.loads(register.import_state(""))["students"] == []


def test_csv_report():
    eng = fresh()
    a, b = person(), person()
    eng.faces = [face(a, 0), face(b, 50)]
    register.scan(*blank())
    register.enroll(0, "Zola")
    register.enroll(1, "Amara")
    register.mark_present("2026-12-01")
    eng.faces = [face(photo_of(a))]
    register.scan(*blank())
    register.mark_present("2026-12-02")
    rows = list(csv.reader(io.StringIO(register.export_csv())))
    assert rows[0] == ["Student", "2026-12-01", "2026-12-02", "Days present", "Attendance %"]
    assert rows[1] == ["Amara", "Present", "Absent", "1", "50"]
    assert rows[2] == ["Zola", "Present", "Present", "2", "100"]
    assert rows[-1] == ["Present (total)", "2", "1"]


def test_group_faces_from_class_photos_and_name_a_group():
    eng = fresh()
    a, b = person(), person()
    eng.faces = [face(photo_of(a)), face(photo_of(b))]
    register.pool_add(*blank(), 1)
    eng.faces = [face(photo_of(a)), face(photo_of(a))]
    register.pool_add(*blank(), 2)
    groups = json.loads(register.pool_group())["groups"]
    assert [g["size"] for g in groups] == [3, 1] and groups[0]["known"] is None
    register.pool_enroll_group(groups[0]["group"], "Sipho")
    (row,) = json.loads(register.summary())["students"]
    assert row["name"] == "Sipho" and row["photos"] == 3
    # The same group now looks like an enrolled student.
    assert json.loads(register.pool_group())["groups"][0]["known"] == "Sipho"
    register.pool_clear()
    assert json.loads(register.pool_group())["groups"] == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
