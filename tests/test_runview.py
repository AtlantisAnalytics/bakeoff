import pytest
from weekfix import make_bundle

from bakeoff.bundle import verify_bundle
from bakeoff.runview import RunViewError, ineligible_reasons, load_run, model_key

RULES = {"min_context": 16384, "min_decode_tps": 10.0}
G = {"general/gsm8k": [True, True, False, True], "structured/json": [True, False]}


def _mk(tmp_path, **kw):
    kw.setdefault("label", "Test-Model-A")
    kw.setdefault("weights", "Test-Model-A")
    kw.setdefault("envelope", "lab-box-7 24 GB")
    kw.setdefault("grades", G)
    return make_bundle(tmp_path, **kw)


def test_fixture_verifies(tmp_path):
    assert verify_bundle(_mk(tmp_path), None, None) == []


def test_load_run_basic(tmp_path):
    run = load_run(_mk(tmp_path))
    assert run.tracks["general"] == 0.75
    assert run.items["general/gsm8k"] == {
        "gsm8k-0": True,
        "gsm8k-1": True,
        "gsm8k-2": False,
        "gsm8k-3": True,
    }
    assert run.short_decode == 40.0 and run.max_context == 32768
    assert run.size_vram == 8_000_000_000
    assert run.harness["version"] == "0.1.0" and run.harness["git_commit"]
    assert run.suites["general/gsm8k"]["n"] == 4
    assert run.status == "complete" and run.bundle_format == "m2"
    assert model_key(run) == ("Test-Model-A", "Q4_K_M", "ollama")
    assert run.model["label"] == "Test-Model-A" and run.envelope == "lab-box-7 24 GB"
    assert ineligible_reasons(run, RULES) == []


def test_missing_speed_and_fit(tmp_path):
    run = load_run(_mk(tmp_path, speed=False, fit=False))
    assert run.short_decode is None and run.max_context is None
    assert ineligible_reasons(run, RULES) == ["no_fit", "no_speed"]


def test_incomplete_first(tmp_path):
    run = load_run(_mk(tmp_path, status="incomplete", speed=False))
    assert ineligible_reasons(run, RULES)[0] == "status_incomplete"


def test_thresholds(tmp_path):
    assert ineligible_reasons(load_run(_mk(tmp_path, decode=9.9)), RULES) == ["decode_below_min"]
    run = load_run(_mk(tmp_path, max_context=8192, label="B", weights="B"))
    assert ineligible_reasons(run, RULES) == ["context_below_min"]


def test_inconclusive_fit_below_min_names_the_cause(tmp_path):
    import dataclasses

    run = load_run(_mk(tmp_path, max_context=8192, label="C", weights="C"))
    stopped = dataclasses.replace(run, fit={**run.fit, "inconclusive_at": 16384})
    assert ineligible_reasons(stopped, RULES) == ["fit_inconclusive"]
    none_passed = dataclasses.replace(stopped, max_context=None)
    assert ineligible_reasons(none_passed, RULES) == ["fit_inconclusive"]


def test_inconclusive_fit_above_min_is_eligible(tmp_path):
    import dataclasses

    run = load_run(_mk(tmp_path, max_context=32768, label="D", weights="D"))
    stopped = dataclasses.replace(run, fit={**run.fit, "inconclusive_at": 65536})
    assert ineligible_reasons(stopped, RULES) == []


def test_private_suite_from_private_dir(tmp_path):
    p = _mk(tmp_path, private=("general/gsm8k",))
    assert (p / "private" / "general.gsm8k.jsonl").is_file()
    run = load_run(p)
    assert run.suites["general/gsm8k"]["split"] == "private"
    assert len(run.items["general/gsm8k"]) == 4


def test_judge_suite_left_out(tmp_path):
    run = load_run(_mk(tmp_path, judge=("general/open-ended",)))
    assert "general/open-ended" in run.suites
    assert "general/open-ended" not in run.items


def test_m1_bundle(tmp_path):
    run = load_run(_mk(tmp_path, fmt="m1"))
    assert run.bundle_format == "m1"
    assert "extractable_accuracy" not in run.suites["structured/json"]


def test_m2_has_extractable(tmp_path):
    run = load_run(_mk(tmp_path))
    assert "extractable_accuracy" in run.suites["structured/json"]


def test_distinct_ids_and_hashes(tmp_path):
    a = load_run(_mk(tmp_path))
    b = load_run(_mk(tmp_path, label="Test-Model-B", weights="Test-Model-B"))
    assert a.run_id != b.run_id and a.bundle_sha256 != b.bundle_sha256


def test_missing_and_corrupt_bundle(tmp_path):
    with pytest.raises(RunViewError):
        load_run(tmp_path / "nope")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "bundle.json").write_text("{not json")
    with pytest.raises(RunViewError):
        load_run(tmp_path / "bad")


def test_missing_item_file(tmp_path):
    p = _mk(tmp_path)
    (p / "quality" / "general.gsm8k.jsonl").unlink()
    with pytest.raises(RunViewError):
        load_run(p)


def test_outputs_hashed(tmp_path):
    from bakeoff.hashing import sha256_hex

    outs = {"general/gsm8k": ["four", None, "x", "y"], "structured/json": ["{}", "[]"]}
    run = load_run(_mk(tmp_path, outputs=outs))
    assert run.outputs["general/gsm8k"]["gsm8k-0"] == sha256_hex(b"four")
    assert run.outputs["general/gsm8k"]["gsm8k-1"] == sha256_hex(b"")
    assert set(run.outputs) == {"general/gsm8k", "structured/json"}


def test_duplicate_item_id_refused(tmp_path):
    """A repeated id must not let a later record overwrite an earlier verdict."""
    p = _mk(tmp_path)
    with (p / "quality" / "general.gsm8k.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "gsm8k-2", "pass": true, "error": null}\n')
    with pytest.raises(RunViewError, match="gsm8k-2.*repeated"):
        load_run(p)


@pytest.mark.parametrize("name", ["gsm8k-copy", "../../outside"])
def test_item_file_must_be_a_listed_bundle_file(tmp_path, name):
    """Records are read only from files bundle.json lists (and so verify hashed)."""
    import json
    import shutil

    p = _mk(tmp_path)
    meta = json.loads((p / "bundle.json").read_text(encoding="utf-8"))
    suite = next(s for s in meta["quality"]["suites"] if s["key"] == "general/gsm8k")
    suite["name"] = name
    (p / "bundle.json").write_text(json.dumps(meta), encoding="utf-8")
    target = p / "quality" / f"general.{name}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(p / "quality" / "general.gsm8k.jsonl", target)
    with pytest.raises(RunViewError, match="not a listed bundle file"):
        load_run(p)


def test_load_run_reads_items_from_store(tmp_path, fake_store):
    from weekfix import KEPT_RUN, push_all, split

    from bakeoff.store import Store

    b = _mk(tmp_path, outputs={"general/gsm8k": ["a", "b", "c", "d"]})
    full = load_run(b)
    push_all(fake_store, b)
    split(b, KEPT_RUN)
    with pytest.raises(RunViewError):
        load_run(b)
    got = load_run(b, store=Store.from_env(tmp_path))
    assert got.items == full.items and got.outputs == full.outputs


def test_load_run_maps_store_error(tmp_path, fake_store):
    from weekfix import KEPT_RUN, split

    from bakeoff.store import Store

    b = _mk(tmp_path)
    split(b, KEPT_RUN)
    with pytest.raises(RunViewError, match="unavailable"):
        load_run(b, store=Store.from_env(tmp_path))
