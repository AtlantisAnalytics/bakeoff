import json
import os
import shutil
from pathlib import Path

import pytest
from weekfix import KEPT_RUN, make_bundle, push_all, split

import bakeoff.publish as pub
from bakeoff.bundle import _bundle_hash, verify_bundle, write_bundle
from bakeoff.hashing import sha256_hex
from bakeoff.publish import PublishError, publish, week_docs, write_picks
from bakeoff.store import Store
from bakeoff.web.pages import week_page
from bakeoff.week import validate_week
from bakeoff.weekcfg import load_site, load_tiers

REPO = Path(__file__).resolve().parents[1]
W1 = "2026-10-19"
W2 = "2026-10-26"
AT1 = "2026-10-19T07:00:00Z"
AT2 = "2026-10-26T07:00:00Z"
ATC = "2026-10-20T08:00:00Z"  # a correction of week 1
ENV24 = "1× RTX 3090 Ti 24 GB"
ENV12 = "1× RTX 3060 12 GB"
GSM = "general/gsm8k"


def g(k, n=10):
    return [True] * k + [False] * (n - k)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    r.mkdir()
    for name in ("tiers.toml", "site.toml"):
        shutil.copy(REPO / name, r / name)
    return r


def bundle(root, weights, k=6, *, sub="runs", envelope=ENV24, **kw):
    return make_bundle(
        root / sub, label=weights, weights=weights, envelope=envelope, grades={GSM: g(k)}, **kw
    )


CHAT = "general/chat"  # judge-scored


def judge_bundle(root, name, a, b, counts=(3, 1, 1)):
    meta = {
        "bundle_format": "judge-m1",
        "status": "complete",
        "status_reason": None,
        "a": a,
        "b": b,
        "suite": {"key": CHAT, "hash": sha256_hex(CHAT.encode())},  # make_bundle's default hash
        "judge_model": "judge-x",
        "counts": {"a": counts[0], "b": counts[1], "tie": counts[2]},
        "call_errors": 0,
    }
    out = root / "judges" / name
    write_bundle(out, meta, {"items.jsonl": [{"id": "chat-0", "result": "a"}]})
    return out


def sha(path):
    return json.loads((path / "bundle.json").read_text(encoding="utf-8"))["bundle_sha256"]


def week_toml(root, runs, *, week=W1, at=None, judges=(), correction=None, name=None, raw=None):
    """runs: list of (bundle path or raw string, tier). A correction defaults to a later time."""
    if at is None:
        at = AT1 if correction is None else ATC
    lines = [f'week = "{week}"', f'published_at = "{at}"', ""]
    for path, tier in runs:
        rel = path if isinstance(path, str) else path.relative_to(root).as_posix()
        lines += [
            "[[run]]",
            f'bundle = "{rel}"',
            f'tier = "{tier}"',
            'license = "Apache-2.0"',
            'source_url = "https://example.org/model"',
            "",
        ]
    for path in judges:
        lines += ["[[judge]]", f'bundle = "{path.relative_to(root).as_posix()}"', ""]
    if correction is not None:
        lines += ["[correction]", f'note = "{correction}"', ""]
    out = root / (name or f"{week}.toml")
    out.write_text(raw if raw is not None else "\n".join(lines), encoding="utf-8")
    return out


def run(toml, root):
    return publish(toml, root, username="alice", denylist=None)


def no_week(root, week=W1):
    results = root / "results"
    assert not (results / week).exists()
    if results.exists():
        assert not [p.name for p in results.iterdir() if p.name.startswith(".")]


def tree(path):
    return {
        p.relative_to(path).as_posix(): p.read_bytes()
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


def doc_of(root, week=W1):
    return json.loads((root / "results" / week / "week.json").read_text(encoding="utf-8"))


# --- happy path ---------------------------------------------------------------------------------


def test_happy_path(root):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    toml = week_toml(root, [(a, "24gb"), (b, "24gb")])
    out = run(toml, root)
    assert out == root / "results" / W1
    assert (out / "week.toml").read_bytes() == toml.read_bytes()
    assert (out / "tiers.toml").read_bytes() == (root / "tiers.toml").read_bytes()
    doc = doc_of(root)
    assert validate_week(doc) == []
    assert doc["revision"] == 1 and doc["published_at"] == AT1 and doc["corrections"] == []
    for src in (a, b):
        copy = out / "runs" / src.name
        assert verify_bundle(copy, "alice", None) == []
        assert sha(copy) == sha(src)
        assert tree(copy) == tree(src)
    picks = json.loads((root / "results" / "picks.json").read_text(encoding="utf-8"))
    assert picks == doc["picks_after"]
    assert picks["24gb"]["general"]["run_id"] == a.name
    raw = (out / "week.json").read_bytes()
    assert raw == (
        json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    assert "×" in raw.decode("utf-8")  # ensure_ascii=False
    assert [d["week"] for d in week_docs(root)] == [W1]
    no_week(root, "never")  # no staging or .old leftovers


def test_judge_bundle_is_copied_and_mapped(root):
    a, b = bundle(root, "base", 6, judge=(CHAT,)), bundle(root, "small", 4, judge=(CHAT,))
    j = judge_bundle(root, "judge-chat-1", sha(a), sha(b))
    out = run(week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), root)
    assert sha(out / "judge" / "judge-chat-1") == sha(j)
    tier = next(t for t in doc_of(root)["tiers"] if t["id"] == "24gb")
    assert tier["judge"] == [
        {
            "a": a.name,
            "b": b.name,
            "wins": 3,
            "ties": 1,
            "losses": 1,
            "errors": 0,
            "judge_model": "judge-x",
            "bundle_sha256": sha(j),
        }
    ]


def test_incomplete_run_is_published_but_ineligible(root):
    a, b = bundle(root, "base", 6), bundle(root, "partial", 9, status="incomplete")
    out = run(week_toml(root, [(a, "24gb"), (b, "24gb")]), root)
    assert (out / "runs" / b.name / "bundle.json").is_file()
    runs = {r["run_id"]: r for t in doc_of(root)["tiers"] for r in t["runs"]}
    assert runs[b.name]["eligible"] is False
    assert "status_incomplete" in runs[b.name]["ineligible_reasons"]


def test_reproducible(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    a, b = bundle(src, "base", 6), bundle(src, "small", 4)
    trees = []
    for name in ("one", "two"):
        r = tmp_path / name
        r.mkdir()
        for f in ("tiers.toml", "site.toml"):
            shutil.copy(REPO / f, r / f)
        shutil.copytree(src / "runs", r / "runs")
        toml = week_toml(r, [(r / "runs" / a.name, "24gb"), (r / "runs" / b.name, "24gb")])
        run(toml, r)
        trees.append(tree(r / "results"))
    assert trees[0] == trees[1]
    assert f"{W1}/week.json" in trees[0] and "picks.json" in trees[0]


def test_week_docs_and_picks_when_empty(root):
    assert week_docs(root) == []
    write_picks(root)
    assert (root / "results" / "picks.json").read_bytes() == b"{}\n"


# --- refusals -----------------------------------------------------------------------------------


def refused(root, toml, match, week=W1):
    with pytest.raises(PublishError, match=match):
        run(toml, root)
    no_week(root, week)


def test_refuses_corrupted_bundle(root):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    with (b / "quality" / "general.gsm8k.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "gsm8k-99", "pass": true, "error": null}\n')
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")]), "hash_mismatch")


def test_refuses_scrub_finding_in_label(root):
    a = bundle(root, "base", 6)
    b = make_bundle(
        root / "runs",
        label="/home/alice/models/small",  # scrub-ok
        weights="small",
        envelope=ENV24,
        grades={GSM: g(4)},
    )
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")]), "home_path")


def test_refuses_username_in_week_toml(root):
    a = bundle(root, "base", 6)
    text = week_toml(root, [(a, "24gb")]).read_text(encoding="utf-8")
    raw = text.replace("https://example.org/model", "https://example.org/alice")
    refused(root, week_toml(root, [], raw=raw), "username")


def test_refuses_scrub_finding_only_in_week_toml_comment(root):
    a = bundle(root, "base", 6)
    text = week_toml(root, [(a, "24gb")]).read_text(encoding="utf-8")
    raw = "# copied from /Users/alice/weeks\n" + text  # scrub-ok
    refused(root, week_toml(root, [], raw=raw), "week.toml.*home_path")


def test_refuses_absolute_path_in_week_toml(root):
    a = bundle(root, "base", 6)
    refused(root, week_toml(root, [(a.as_posix(), "24gb")]), "absolute")


def test_refuses_duplicate_run_id(root):
    a = bundle(root, "base", 6)
    dup = root / "other" / a.name
    shutil.copytree(a, dup)
    refused(root, week_toml(root, [(a, "24gb"), (dup, "24gb")]), "bundle directory name")


def test_refuses_directory_name_not_matching_run_id(root):
    a = bundle(root, "base", 6)
    renamed = root / "runs" / "copy-of-base"
    a.rename(renamed)
    refused(root, week_toml(root, [(renamed, "24gb")]), "does not match its bundle.json run_id")


def test_refuses_symlinked_bundle_directory(root):
    a = bundle(root, "base", 6)
    link = root / "runs" / "linked"
    link.symlink_to(a, target_is_directory=True)
    refused(root, week_toml(root, [(link, "24gb")]), "is a symlink")


def test_refuses_judge_with_same_run_twice(root):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    j = judge_bundle(root, "judge-chat-1", sha(a), sha(a))
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), "same run")


def test_refuses_judge_with_non_string_side(root):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    j = judge_bundle(root, "judge-chat-1", [sha(a)], sha(b))
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), "must be a bundle")


@pytest.mark.parametrize("tamper", ["jsonl", "unlisted"])
def test_refuses_tampered_staged_copy(root, monkeypatch, tamper):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    real = shutil.copytree

    def copy_then_tamper(src, dst, *args, **kw):
        out = real(src, dst, *args, **kw)
        if Path(dst).parent.name != "runs":  # copytree recurses through the patched name
            return out
        if tamper == "jsonl":
            with (Path(dst) / "quality" / "general.gsm8k.jsonl").open("a", encoding="utf-8") as f:
                f.write('{"id": "gsm8k-99", "pass": true, "error": null}\n')
        else:
            (Path(dst) / "notes.txt").write_text("from /home/alice/runs\n")  # scrub-ok
        return out

    monkeypatch.setattr(pub.shutil, "copytree", copy_then_tamper)
    kind = "hash_mismatch" if tamper == "jsonl" else "home_path"
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")]), f"copied run.*{kind}")


def test_refuses_envelope_not_matching_tier(root):
    a = bundle(root, "base", 6)
    refused(root, week_toml(root, [(a, "12gb")]), "envelope")


def test_refuses_bad_status(root):
    a, b = bundle(root, "base", 6), bundle(root, "odd", 4, status="aborted")
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")]), "status")


def test_refuses_judge_naming_run_outside_week(root):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    j = judge_bundle(root, "judge-chat-1", sha(a), "f" * 64)
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), "not in this week")


def test_refuses_judge_on_a_suite_the_runs_do_not_have(root):
    """A judge's records come from its suite: only a public suite both runs carry is published."""
    a, b = bundle(root, "base", 6, judge=(CHAT,)), bundle(root, "small", 4)
    j = judge_bundle(root, "judge-chat-1", sha(a), sha(b))
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), "not a public suite")


def test_refuses_judge_whose_suite_hash_differs(root):
    a = bundle(root, "base", 6, judge=(CHAT,), suite_hashes={CHAT: "e" * 64})
    b = bundle(root, "small", 4, judge=(CHAT,))
    j = judge_bundle(root, "judge-chat-1", sha(a), sha(b))
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), "not a public suite")


def test_refuses_existing_week_without_correction(root):
    a = bundle(root, "base", 6)
    toml = week_toml(root, [(a, "24gb")])
    run(toml, root)
    before = tree(root / "results")
    with pytest.raises(PublishError, match=r"\[correction\]"):
        run(toml, root)
    assert tree(root / "results") == before


def test_refuses_correction_for_missing_week(root):
    a = bundle(root, "base", 6)
    refused(root, week_toml(root, [(a, "24gb")], correction="Re-graded."), "does not exist")


def test_refuses_new_week_older_than_published(root):
    a = bundle(root, "base", 6)
    run(week_toml(root, [(a, "24gb")], week=W2, at=AT2), root)
    refused(root, week_toml(root, [(a, "24gb")]), "later week")


def test_refuses_missing_denylist(root):
    a = bundle(root, "base", 6)
    toml = week_toml(root, [(a, "24gb")])
    with pytest.raises(PublishError, match="denylist"):
        publish(toml, root, username=None, denylist=root / "nope.txt")
    no_week(root)


def test_denylist_term_in_bundle_refused(root):
    a = bundle(root, "lab-box-7 base", 6)
    deny = root / "deny.txt"
    deny.write_text("lab-box-7\n", encoding="utf-8")
    with pytest.raises(PublishError, match="denylist"):
        publish(week_toml(root, [(a, "24gb")]), root, username=None, denylist=deny)
    no_week(root)


def test_refuses_leftover_old_week(root):
    a = bundle(root, "base", 6)
    (root / "results" / f".{W1}.old").mkdir(parents=True)
    with pytest.raises(PublishError, match="leftover"):
        run(week_toml(root, [(a, "24gb")]), root)
    assert (root / "results" / f".{W1}.old").is_dir()


# --- week 2 and corrections ---------------------------------------------------------------------


def week1(root):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    run(week_toml(root, [(a, "24gb"), (b, "24gb")]), root)
    return a, b


def test_week2_picks_before_from_week1(root):
    a, _ = week1(root)
    # A re-run of the pick (same weights/quant/runtime, new run_id) and a weaker challenger.
    rerun = bundle(root, "base", 6, sub="runs2")
    worse = bundle(root, "worse", 3, sub="runs2")
    run(week_toml(root, [(rerun, "24gb"), (worse, "24gb")], week=W2, at=AT2), root)
    doc = doc_of(root, W2)
    tier = next(t for t in doc["tiers"] if t["id"] == "24gb")
    assert tier["pick_status"] == {"general": "re-measured"}
    pick = doc["picks_after"]["24gb"]["general"]
    assert pick["since_week"] == W1 and pick["run_id"] == rerun.name
    runs = {r["run_id"]: r for r in tier["runs"]}
    assert runs[rerun.name]["role"] == "pick"
    assert runs[worse.name]["verdicts"]["general"]["final"] == "hold"
    picks = json.loads((root / "results" / "picks.json").read_text(encoding="utf-8"))
    assert picks == doc["picks_after"]
    assert [d["week"] for d in week_docs(root)] == [W1, W2]


def test_tier_without_runs_keeps_its_pick(root):
    week1(root)
    other = bundle(root, "tiny", 6, sub="runs2", envelope=ENV12)
    run(week_toml(root, [(other, "12gb")], week=W2, at=AT2), root)
    doc = doc_of(root, W2)
    assert doc["picks_after"]["24gb"] == doc_of(root)["picks_after"]["24gb"]
    tier = next(t for t in doc["tiers"] if t["id"] == "24gb")
    assert tier["pick_status"] == {"general": "not_re-measured"}


def test_correction_raises_revision(root):
    a, b = week1(root)
    toml = week_toml(
        root, [(a, "24gb"), (b, "24gb")], at="2026-10-20T08:00:00Z", correction="Re-graded."
    )
    out = run(toml, root)
    doc = doc_of(root)
    assert doc["revision"] == 2
    assert doc["published_at"] == AT1
    assert doc["corrections"] == [
        {"revision": 2, "published_at": "2026-10-20T08:00:00Z", "note": "Re-graded."}
    ]
    assert (out / "week.toml").read_bytes() == toml.read_bytes()
    assert validate_week(doc) == []
    no_week(root, "never")


def test_correction_may_change_runs_without_later_week(root):
    a, b = week1(root)
    run(week_toml(root, [(b, "24gb")], correction="Dropped a run."), root)
    doc = doc_of(root)
    assert doc["picks_after"]["24gb"]["general"]["run_id"] == b.name
    assert not (root / "results" / W1 / "runs" / a.name).exists()
    picks = json.loads((root / "results" / "picks.json").read_text(encoding="utf-8"))
    assert picks["24gb"]["general"]["run_id"] == b.name


def test_correction_refused_when_later_week_depends_on_picks(root):
    a, b = week1(root)
    rerun = bundle(root, "base", 6, sub="runs2")
    run(week_toml(root, [(rerun, "24gb")], week=W2, at=AT2), root)
    before = tree(root / "results")
    with pytest.raises(PublishError, match="later week"):
        run(week_toml(root, [(b, "24gb")], correction="Dropped a run."), root)
    assert tree(root / "results") == before
    no_week(root, "never")


def test_correction_allowed_with_later_week_if_picks_unchanged(root):
    a, b = week1(root)
    rerun = bundle(root, "base", 6, sub="runs2")
    run(week_toml(root, [(rerun, "24gb")], week=W2, at=AT2), root)
    run(week_toml(root, [(a, "24gb"), (b, "24gb")], correction="Note only."), root)
    assert doc_of(root)["revision"] == 2
    picks = json.loads((root / "results" / "picks.json").read_text(encoding="utf-8"))
    assert picks == doc_of(root, W2)["picks_after"]


def test_correction_reuses_published_bundle_paths(root):
    a, b = week1(root)
    pub_a = root / "results" / W1 / "runs" / a.name
    pub_b = root / "results" / W1 / "runs" / b.name
    shutil.rmtree(a.parent)  # the raw runs are gone; only the published copies remain
    run(week_toml(root, [(pub_a, "24gb"), (pub_b, "24gb")], correction="Re-graded."), root)
    assert doc_of(root)["revision"] == 2
    assert sha(root / "results" / W1 / "runs" / a.name) == sha(pub_a)


def test_correction_refuses_changed_bundle_for_same_run_id(root):
    a, b = week1(root)
    changed = bundle(root, "base", 9, sub="runs2", run_id=a.name)
    assert sha(changed) != sha(a)
    before = tree(root / "results")
    with pytest.raises(PublishError, match="immutable"):
        run(week_toml(root, [(changed, "24gb"), (b, "24gb")], correction="Swap."), root)
    assert tree(root / "results") == before


def test_correction_refuses_changed_judge_bundle(root):
    a, b = bundle(root, "base", 6, judge=(CHAT,)), bundle(root, "small", 4, judge=(CHAT,))
    j = judge_bundle(root, "judge-chat-1", sha(a), sha(b))
    run(week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), root)
    shutil.rmtree(j)
    j2 = judge_bundle(root, "judge-chat-1", sha(a), sha(b), counts=(1, 3, 1))
    before = tree(root / "results")
    with pytest.raises(PublishError, match="immutable"):
        run(week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j2], correction="Re-judged."), root)
    assert tree(root / "results") == before


def test_new_week_refuses_changed_bundle_for_published_run_id(root):
    a, _ = week1(root)
    changed = bundle(root, "base", 9, sub="runs2", run_id=a.name)
    refused(root, week_toml(root, [(changed, "24gb")], week=W2, at=AT2), "immutable", week=W2)


def test_correction_refuses_other_rules(root):
    a, b = week1(root)
    path = root / "results" / W1 / "week.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["rules"]["resamples"] = 500
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(PublishError, match="rules"):
        run(week_toml(root, [(a, "24gb"), (b, "24gb")], correction="Re-graded."), root)


# --- interruption and failed swaps --------------------------------------------------------------


def test_interrupted_copy_cleans_staging_and_rerun_succeeds(root, monkeypatch):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    toml = week_toml(root, [(a, "24gb"), (b, "24gb")])
    real = shutil.copytree
    calls = []

    def flaky(src, dst, *args, **kw):
        calls.append(src)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(src, dst, *args, **kw)

    monkeypatch.setattr(pub.shutil, "copytree", flaky)
    with pytest.raises(KeyboardInterrupt):
        run(toml, root)
    assert len(calls) == 2
    no_week(root)
    monkeypatch.setattr(pub.shutil, "copytree", real)
    assert run(toml, root) == root / "results" / W1


def test_interrupt_right_after_first_swap_rename_keeps_old_week(root, monkeypatch):
    a, b = week1(root)
    before = tree(root / "results")
    real = os.rename

    def rename_then_interrupt(src, dst):
        real(src, dst)
        if Path(dst).name == f".{W1}.old":
            raise KeyboardInterrupt  # the rename happened; control never got past it

    monkeypatch.setattr(pub.os, "rename", rename_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(week_toml(root, [(b, "24gb")], correction="Dropped a run."), root)
    monkeypatch.setattr(pub.os, "rename", real)
    assert tree(root / "results") == before
    no_week(root, "never")


def test_write_picks_failure_after_swap_is_reported_as_published(root, monkeypatch):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)

    def boom(root):
        raise OSError("disk full")

    monkeypatch.setattr(pub, "write_picks", boom)
    with pytest.raises(PublishError, match=f"week {W1} published; picks.json not updated"):
        run(week_toml(root, [(a, "24gb"), (b, "24gb")]), root)
    assert (root / "results" / W1 / "week.json").is_file()
    assert not (root / "results" / "picks.json").exists()
    no_week(root, "never")


def test_failed_correction_swap_keeps_old_week(root, monkeypatch):
    a, b = week1(root)
    before = tree(root / "results")
    real = os.rename
    calls = []

    def flaky(src, dst):
        calls.append((Path(src).name, Path(dst).name))
        if len(calls) == 2:  # old -> .old succeeded; staging -> week fails
            raise KeyboardInterrupt
        return real(src, dst)

    monkeypatch.setattr(pub.os, "rename", flaky)
    with pytest.raises(KeyboardInterrupt):
        run(week_toml(root, [(b, "24gb")], correction="Dropped a run."), root)
    monkeypatch.setattr(pub.os, "rename", real)
    assert calls[0] == (W1, f".{W1}.old")
    assert tree(root / "results") == before
    no_week(root, "never")


def test_week_docs_refuses_week_dir_without_week_json(root):
    (root / "results" / W1).mkdir(parents=True)
    with pytest.raises(PublishError, match="week.json"):
        week_docs(root)


# --- private suites (ruling 13: fail closed) ----------------------------------------------------


def test_refuses_run_with_private_suite(root):
    a = bundle(root, "base", 6)
    b = make_bundle(
        root / "runs",
        label="secret",
        weights="secret",
        envelope=ENV24,
        grades={GSM: g(6), "general/holdout": g(5)},
        private=("general/holdout",),
    )
    assert (b / "private").is_dir()
    refused(
        root,
        week_toml(root, [(a, "24gb"), (b, "24gb")]),
        f"run {b.name}.*private-suite publishing is not yet supported",
    )


def test_refuses_run_with_private_split_even_without_private_files(root, monkeypatch):
    a = bundle(root, "base", 6)
    real = pub.load_run

    def private_split(path, store=None):
        view = real(path, store)
        for s in view.suites.values():
            s["split"] = "private"
        return view

    monkeypatch.setattr(pub, "load_run", private_split)
    refused(root, week_toml(root, [(a, "24gb")]), f"run {a.name}.*private")


def test_refuses_run_whose_bundle_lists_an_unstarted_private_suite(root, monkeypatch):
    """A run that stopped before its private suite started has no quality summary and no
    private/ folder for it, but bundle.json's top-level suites still name it, with its hash."""
    a = bundle(root, "base", 6)
    real = pub._verify

    def listed_private(path, what, *args, **kw):
        meta = real(path, what, *args, **kw)
        if what == "run":
            meta = {
                **meta,
                "suites": [*meta.get("suites", []), {"key": "general/holdout", "split": "private"}],
            }
        return meta

    monkeypatch.setattr(pub, "_verify", listed_private)
    refused(
        root,
        week_toml(root, [(a, "24gb")]),
        rf"run {a.name}.*private suite\(s\) \['general/holdout'\]",
    )


# --- overrides ----------------------------------------------------------------------------------


def test_refuses_override_not_consumed_by_any_tier(root, monkeypatch):
    """Defensive: an override whose tier is never assessed is an error, not silently ignored."""
    from dataclasses import replace

    from bakeoff.weekcfg import Override

    a = bundle(root, "base", 6)
    real = pub.load_week

    def with_stray_override(path, tiers):
        inp = real(path, tiers)
        stray = Override("12gb", "general", a.name, "hold", "wrong tier")
        return replace(inp, overrides=[*inp.overrides, stray])

    monkeypatch.setattr(pub, "load_week", with_stray_override)
    refused(root, week_toml(root, [(a, "24gb")]), "override.*12gb.*not applied")


# --- bundle format and correction timestamps ----------------------------------------------------


def test_refuses_unknown_run_bundle_format(root):
    a = bundle(root, "base", 6)
    b = bundle(root, "future", 4, fmt="m3")
    refused(root, week_toml(root, [(a, "24gb"), (b, "24gb")]), f"run {b.name}.*bundle_format")


def test_accepts_m1_bundle(root):
    a = bundle(root, "base", 6, fmt="m1")
    run(week_toml(root, [(a, "24gb")]), root)
    assert doc_of(root)["revision"] == 1


@pytest.mark.parametrize("at", [AT1, "2026-10-19T06:59:59Z"])
def test_correction_must_be_later_than_the_original(root, at):
    a, b = week1(root)
    before = tree(root / "results")
    with pytest.raises(PublishError, match="published_at.*later"):
        run(week_toml(root, [(a, "24gb"), (b, "24gb")], at=at, correction="Re-graded."), root)
    assert tree(root / "results") == before


def test_correction_must_be_later_than_the_last_correction(root):
    a, b = week1(root)
    run(week_toml(root, [(a, "24gb"), (b, "24gb")], correction="First."), root)
    before = tree(root / "results")
    for at in (ATC, "2026-10-19T08:00:00Z"):
        with pytest.raises(PublishError, match=f"published_at.*later.*{ATC}"):
            run(week_toml(root, [(a, "24gb"), (b, "24gb")], at=at, correction="Again."), root)
    assert tree(root / "results") == before
    run(
        week_toml(root, [(a, "24gb"), (b, "24gb")], at="2026-10-21T08:00:00Z", correction="Ok."),
        root,
    )
    assert doc_of(root)["revision"] == 3


# --- split weeks --------------------------------------------------------------------------------

SPLIT = (
    f'[[layout]]\nfrom = "{W1}"\nrun = ["bundle.json", "speed.jsonl", "fit.jsonl"]\n'
    'judge = ["bundle.json"]\n'
)
ALL = f'[[layout]]\nfrom = "{W1}"\nkeep = "all"\n'
KEPT = KEPT_RUN | {"bundle.json"}


def layout(root, text):
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "layout.toml").write_text(text)


def add_sample(b):
    """List and write a non-quality file (like samples/) in bundle b, rehashing bundle.json."""
    (b / "samples").mkdir()
    (b / "samples" / "s.jsonl").write_text('{"id": "s-0"}\n')
    meta = json.loads((b / "bundle.json").read_text())
    meta["files"]["samples/s.jsonl"] = sha256_hex((b / "samples" / "s.jsonl").read_bytes())
    meta.pop("bundle_sha256")
    meta["bundle_sha256"] = _bundle_hash(meta)
    (b / "bundle.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta["files"]["samples/s.jsonl"]


def names_in(path):
    return {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}


def test_split_week_stages_only_kept_files(root, tmp_path, fake_store):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    push_all(fake_store, a)
    push_all(fake_store, b)
    layout(root, SPLIT)
    out = run(week_toml(root, [(a, "24gb"), (b, "24gb")]), root)
    for src in (a, b):
        assert names_in(out / "runs" / src.name) == KEPT
        got = verify_bundle(out / "runs" / src.name, "alice", None, kept=KEPT, offline=True)
        assert got == []
    root2 = tmp_path / "root2"
    root2.mkdir()
    for name in ("tiers.toml", "site.toml"):
        shutil.copy(REPO / name, root2 / name)
    a2, b2 = bundle(root2, "base", 6), bundle(root2, "small", 4)
    layout(root2, ALL)
    out2 = run(week_toml(root2, [(a2, "24gb"), (b2, "24gb")]), root2)
    assert (out / "week.json").read_bytes() == (out2 / "week.json").read_bytes()


def test_split_week_refuses_unpushed_objects(root, fake_store):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    push_all(fake_store, a)  # b is not pushed
    layout(root, SPLIT)
    n = 1  # speed.jsonl and fit.jsonl are shared with a; only the quality file is missing
    with pytest.raises(PublishError) as e:
        run(week_toml(root, [(a, "24gb"), (b, "24gb")]), root)
    assert str(e.value) == (
        f"run {b.name}: {n} object(s) not in the store; run bakeoff store push first"
    )
    no_week(root)


def test_check_store_false_skips_existence(root, fake_store):
    a = bundle(root, "base", 6)
    layout(root, SPLIT)
    toml = week_toml(root, [(a, "24gb")])
    with pytest.raises(PublishError, match="not in the store"):
        run(toml, root)
    store = Store.from_env(root)
    out = publish(toml, root, username="alice", denylist=None, store=store, check_store=False)
    assert names_in(out / "runs" / a.name) == KEPT


def test_explicit_store_is_used(root, fake_store):
    a = bundle(root, "base", 6)
    push_all(fake_store, a)
    layout(root, SPLIT)
    store = Store.from_env(root)
    toml = week_toml(root, [(a, "24gb")])
    assert publish(toml, root, username="alice", denylist=None, store=store).is_dir()


def test_withdrawn_samples_tolerated_withdrawn_items_fatal(root, fake_store):
    a = bundle(root, "base", 6)
    sample_sha = add_sample(a)
    push_all(fake_store, a)
    layout(root, SPLIT)
    files = json.loads((a / "bundle.json").read_text())["files"]
    item_sha = files["quality/general.gsm8k.jsonl"]
    split(a, KEPT)

    def withdraw(sha):
        (root / "results" / "withdrawn.toml").write_text(
            f'[[withdrawn]]\nsha256 = "{sha}"\ndate = "2026-10-18"\nreason = "takedown"\n'
            f'bundles = ["{a.name}"]\n'
        )

    withdraw(sample_sha)
    toml = week_toml(root, [(a, "24gb")])
    out = run(toml, root)
    assert names_in(out / "runs" / a.name) == KEPT
    shutil.rmtree(root / "results" / W1)
    withdraw(item_sha)
    with pytest.raises(PublishError, match=r"withdrawn.*2026-10-18.*takedown"):
        run(toml, root)
    no_week(root)


def test_split_judge_bundle_keeps_only_bundle_json(root, fake_store):
    a, b = bundle(root, "base", 6, judge=(CHAT,)), bundle(root, "small", 4, judge=(CHAT,))
    j = judge_bundle(root, "judge-chat-1", sha(a), sha(b))
    for x in (a, b, j):
        push_all(fake_store, x)
    layout(root, SPLIT)
    out = run(week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), root)
    assert names_in(out / "judge" / "judge-chat-1") == {"bundle.json"}


def test_split_judge_unpushed_says_judge(root, fake_store):
    a, b = bundle(root, "base", 6, judge=(CHAT,)), bundle(root, "small", 4, judge=(CHAT,))
    j = judge_bundle(root, "judge-chat-1", sha(a), sha(b))
    push_all(fake_store, a)
    push_all(fake_store, b)
    layout(root, SPLIT)
    with pytest.raises(PublishError, match=r"^judge judge-chat-1: 1 object\(s\) not in the store"):
        run(week_toml(root, [(a, "24gb"), (b, "24gb")], judges=[j]), root)


def test_split_correction_uses_published_copy(root, fake_store):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    for x in (a, b):
        push_all(fake_store, x)
    layout(root, SPLIT)
    run(week_toml(root, [(a, "24gb"), (b, "24gb")]), root)
    before = tree(root / "results" / W1 / "runs" / b.name)
    out = run(week_toml(root, [(a, "24gb"), (b, "24gb")], correction="Re-graded."), root)
    assert doc_of(root)["revision"] == 2
    assert tree(out / "runs" / b.name) == before
    assert names_in(out / "runs" / a.name) == KEPT


def test_all_range_unchanged(root):
    a, b = bundle(root, "base", 6), bundle(root, "small", 4)
    toml = week_toml(root, [(a, "24gb"), (b, "24gb")])
    out = run(toml, root)
    plain = tree(out)
    shutil.rmtree(out)
    (root / "results" / "picks.json").unlink()
    layout(root, ALL)
    out = run(toml, root)
    assert tree(out) == plain
    assert tree(out / "runs" / a.name) == tree(a)


def test_a_new_tier_with_no_earlier_picks_publishes(root):
    # Week 1 is published under the tier list as it was before 48gb existed.
    current = (REPO / "tiers.toml").read_text(encoding="utf-8")
    (root / "tiers.toml").write_text(current.split('[[tier]]\nid = "48gb"')[0], encoding="utf-8")
    run(week_toml(root, [(bundle(root, "base", 6), "24gb")]), root)
    before = (root / "results" / W1 / "week.json").read_bytes()
    shutil.copy(REPO / "tiers.toml", root / "tiers.toml")
    big = bundle(root, "big", 6, envelope="4× RTX 3060 12 GB (tensor parallel)")
    run(week_toml(root, [(big, "48gb")], week=W2, at=AT2), root)
    doc = doc_of(root, W2)
    assert validate_week(doc) == []
    tier = next(t for t in doc["tiers"] if t["id"] == "48gb")
    assert [r["run_id"] for r in tier["runs"]] == [big.name]
    assert (root / "results" / W1 / "week.json").read_bytes() == before


def _mark_48gb_coming(root):
    path = root / "tiers.toml"
    own = 'id = "48gb"\n'
    text = path.read_text(encoding="utf-8")
    assert text.count(own) == 1
    path.write_text(text.replace(own, own + "coming = true\n"), encoding="utf-8")


def test_a_coming_tier_with_runs_is_not_recorded_as_coming(root):
    # tiers.toml still marks 48gb coming, but this week has a 48gb run.
    _mark_48gb_coming(root)
    assert load_tiers(root / "tiers.toml")["48gb"].coming is True
    big = bundle(root, "big", 6, envelope="4× RTX 3060 12 GB (tensor parallel)")
    run(week_toml(root, [(big, "48gb")]), root)
    doc = doc_of(root)
    assert validate_week(doc) == []
    tier = next(t for t in doc["tiers"] if t["id"] == "48gb")
    assert "coming" not in tier
    assert [r["run_id"] for r in tier["runs"]] == [big.name]
    page = week_page(doc, load_site(REPO / "site.toml"))
    section = page.split('id="tier-48gb"')[1].split("</section>")[0]
    assert "Coming soon" not in section
    assert big.name in section


def test_a_week_with_no_48gb_runs_shows_the_tier_as_coming(root):
    _mark_48gb_coming(root)
    run(week_toml(root, [(bundle(root, "base", 6), "24gb")]), root)
    doc = doc_of(root)
    tier = next(t for t in doc["tiers"] if t["id"] == "48gb")
    assert tier["coming"] is True and tier["runs"] == []
    page = week_page(doc, load_site(REPO / "site.toml"))
    section = page.split('id="tier-48gb"')[1].split("</section>")[0]
    assert "Coming soon: this tier isn&#x27;t tested yet." in section
    assert "No run fit this tier this week." not in section
