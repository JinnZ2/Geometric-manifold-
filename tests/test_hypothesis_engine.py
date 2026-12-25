"""Offline tests for scripts/hypothesis_engine.py (dry-run / sample data only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import hypothesis_engine as he  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "scripts" / "sample_findings.json"


@pytest.fixture()
def topics():
    return [
        {"name": "calibration and falsifiability of LLM agents",
         "queries": ["calibration"], "sources": []},
        {"name": "hidden variable detection / causal discovery from residuals",
         "queries": ["residual"], "sources": []},
    ]


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "data").mkdir()
    return tmp_path


def run_explore(topics):
    return he.stage_explore(topics, max_per_topic=5, dry_run=True, sample_path=SAMPLE)


def test_explore_dry_run_uses_sample(topics):
    findings = run_explore(topics)
    assert len(findings) == 5
    assert {f.topic for f in findings} == {t["name"] for t in topics}


def test_dedup_idempotency(topics, workspace):
    log_path = workspace / "data" / "findings_log.jsonl"
    findings = run_explore(topics)
    new1, skipped1 = he.stage_log(findings, log_path)
    assert len(new1) == 5 and skipped1 == 0
    # second run with identical findings changes nothing
    new2, skipped2 = he.stage_log(run_explore(topics), log_path)
    assert new2 == [] and skipped2 == 5
    assert len(he.read_jsonl(log_path)) == 5


def test_claim_creation_and_falsifiability_routing(topics, workspace):
    log_path = workspace / "data" / "findings_log.jsonl"
    unknown = workspace / "data" / "unknown_journal.jsonl"
    new, _ = he.stage_log(run_explore(topics), log_path)
    tree = he.DependencyTree()
    made, unknown_count = he.stage_claim(new, tree, unknown)
    # the hedged "might/perhaps" sample entry routes to unknown journal
    assert unknown_count == 1
    assert len(made) == 4
    rows = he.read_jsonl(unknown)
    assert rows[0]["flag"] == "unfalsifiable"
    for c in made:
        assert c.falsification
        assert c.scope["topic"]


def test_reformulation_escape_hatch(workspace):
    unknown = workspace / "data" / "unknown_journal.jsonl"
    reform = workspace / "data" / "reformulations.jsonl"
    tree = he.DependencyTree()
    claim = he.Claim(text="test claim", falsification="replication contradicts",
                     scope={"topic": "t"})
    tree.add_claim(claim)
    for i in range(3):
        for _ in range(3):
            claim.evaluate(False)  # measured failures, not word-count votes
        stats = he.stage_modify(tree, unknown, reform)
    assert stats["escape_hatched"] == 1
    assert claim.reformulation_count == 3
    assert claim.id not in tree.claims
    rows = he.read_jsonl(unknown)
    assert rows[-1]["flag"] == "escape-hatch"


VOTE_TOPIC = "calibration and falsifiability of LLM agents"
VOTE_SUBJECT = "gated intent estimation lowers handover latency for robots"


def _voted_claim(tree, against=0, in_favour=0, title="A Paper"):
    """Stake one claim and let `stage_test` read abstracts that lean on it."""
    claim = tree.add_claim(he.Claim(
        text=f"On topic {VOTE_TOPIC}, {title} reports: {VOTE_SUBJECT}.",
        falsification="replication contradicts", scope={"topic": VOTE_TOPIC}))
    leaning = [("against", f"{VOTE_SUBJECT} fails", against),
               ("for", f"We confirm {VOTE_SUBJECT}", in_favour)]
    rows = [{"topic": VOTE_TOPIC, "hash": f"{lean}{i}", "title": "", "abstract": text}
            for lean, text, count in leaning for i in range(count)]
    he.stage_test(tree, rows)
    assert (claim.passed, claim.failed) == (in_favour, against)
    return claim, rows


def test_word_count_votes_cannot_drop_a_claim(workspace):
    """Two abstracts leaning against a claim used to reset it, and three resets
    removed it, with nothing measured."""
    unknown = workspace / "data" / "unknown_journal.jsonl"
    reform = workspace / "data" / "reformulations.jsonl"
    tree = he.DependencyTree()
    claim, rows = _voted_claim(tree, against=12)
    text = claim.text
    for _ in range(4):
        assert he.stage_modify(tree, unknown, reform) == {
            "reformulated": 0, "escape_hatched": 0}
        he.stage_test(tree, rows)
    assert claim.id in tree.claims
    assert claim.status == "untested"
    assert claim.text == text and claim.reformulation_count == 0
    assert claim.beta_confidence < 0.1  # the hint is kept
    assert not unknown.exists() and not reform.exists()


def test_word_count_votes_cannot_confirm_a_claim_either(workspace, topics):
    tree = he.DependencyTree()
    for n in range(3):
        claim, _ = _voted_claim(tree, in_favour=5, title=f"Paper {n}")
        assert claim.beta_confidence >= 0.7  # this alone used to read as surviving
        assert claim.status == "untested"
    result = he.stage_consolidate(tree, topics, workspace / "u.jsonl",
                                  workspace / "h.jsonl", workspace / "hypotheses")
    assert result["new_hypotheses"] == []
    body = (workspace / "hypotheses" / f"{he.slugify(VOTE_TOPIC)}.md").read_text()
    supporting = body.split("## Supporting claims", 1)[1].split("\n## ", 1)[0]
    untested = body.split("## Untested claims", 1)[1].split("\n## ", 1)[0]
    assert "Paper 0" not in supporting and "Paper 0" in untested
    assert "votes: 5 for / 0 against" in untested


def test_a_finding_votes_once_however_many_runs_read_it():
    tree = he.DependencyTree()
    claim, rows = _voted_claim(tree, against=1, in_favour=2)
    for _ in range(5):
        he.stage_test(tree, rows)
    assert (claim.passed, claim.failed) == (2, 1)


def test_a_measurement_decides_against_any_number_of_votes(workspace):
    tree = he.DependencyTree()
    claim, _ = _voted_claim(tree, in_favour=9)
    claim.evaluate(False)
    assert claim.status == "active"
    result = he.stage_consolidate(tree, [], workspace / "u.jsonl",
                                  workspace / "h.jsonl", workspace / "hypotheses")
    assert result["hypothesis_files"] == 1
    body = (workspace / "hypotheses" / f"{he.slugify(VOTE_TOPIC)}.md").read_text()
    assert "measured: 0 held / 1 failed" in body
    claim.evaluate(False)
    claim.evaluate(False)
    assert (claim.measured_passed, claim.measured_failed) == (0, 3)
    assert claim.passed == 9  # evaluate() casts no vote
    assert claim.status == "falsified"


def test_a_tree_saved_before_the_split_loads_its_tallies_as_votes(tmp_path):
    path = tmp_path / "claim_tree.json"
    path.write_text(json.dumps({"claims": [
        {"id": "old", "text": "a", "falsification": "f", "passed": 4, "failed": 1,
         "scope": {"topic": "t"}, "beta_confidence": 0.71, "status": "survived"}]}))
    tree = he.load_tree(path)
    claim = tree.claims["old"]
    assert (claim.passed, claim.failed) == (4, 1)
    assert claim.status == "untested"
    claim.evaluate(True)
    he.save_tree(tree, path)
    again = he.load_tree(path).claims["old"]
    assert (again.measured_passed, again.measured_failed) == (1, 0)
    assert again.status == "active"


def test_hidden_scan_does_not_fire_without_a_valid_exogenous_series(workspace):
    """This test previously asserted the opposite, and was passing because of a bug.

    The only candidate that ever fired was `confidence_trend`, which is the residual's
    own source variable. With it excluded, none of the remaining candidates can fire on
    this data: `claim_outcomes` is endogenous too, `source_diversity` is constant by
    construction, and `findings_rate` is constant whenever findings are evenly spread.

    Documenting the real behaviour rather than restoring a green light that meant
    nothing. See docs/hypothesis_engine.md for what the stage would need to work.
    """
    hidden = workspace / "data" / "hidden_variables.jsonl"
    tree = he.DependencyTree()
    for i, (p, f) in enumerate([(5, 0), (0, 5), (5, 0), (0, 5), (5, 0), (0, 5)]):
        tree.add_claim(he.Claim(text=f"claim {i}", falsification="x",
                                passed=p, failed=f, scope={"topic": "t"}))
    findings = [{"date": f"2024-0{(i % 6) + 1}-01", "topic": "t",
                 "source": "arxiv"} for i in range(12)]
    suggestions = he.stage_hidden(tree, findings, hidden)
    assert suggestions == [], (
        "no genuinely exogenous candidate varies here, so any suggestion would be a "
        "self-correlation"
    )


def test_hidden_variable_scan_no_trigger_on_flat(workspace):
    hidden = workspace / "data" / "hidden_variables.jsonl"
    tree = he.DependencyTree()
    for i in range(5):
        tree.add_claim(he.Claim(text=f"c{i}", falsification="x",
                                passed=1, failed=1, scope={"topic": "t"}))
    suggestions = he.stage_hidden(tree, [{"date": "2024-01-01", "source": "arxiv"}],
                                  hidden)
    assert suggestions == []  # mean|residual| = |0.5-0.5| = 0 < 0.1


def test_consolidation_writes_hypothesis_md(topics, workspace):
    log_path = workspace / "data" / "findings_log.jsonl"
    unknown = workspace / "data" / "unknown_journal.jsonl"
    hidden = workspace / "data" / "hidden_variables.jsonl"
    new, _ = he.stage_log(run_explore(topics), log_path)
    tree = he.DependencyTree()
    he.stage_claim(new, tree, unknown)
    result = he.stage_consolidate(tree, topics, unknown, hidden,
                                  workspace / "hypotheses")
    files = list((workspace / "hypotheses").glob("*.md"))
    assert files and result["hypothesis_files"] == len(files)
    body = files[0].read_text()
    for section in ("## Supporting claims", "## Contradicted/refuted claims",
                    "## Untested claims", "## Hidden-variable suspects", "## Open unknowns"):
        assert section in body


def test_claim_tree_save_load_roundtrip(tmp_path):
    tree = he.DependencyTree()
    tree.add_claim(he.Claim(text="a", falsification="f", passed=2, failed=1,
                            scope={"topic": "t"}, source_url="http://x"))
    tree.add_claim(he.Claim(text="b", falsification="f2", reformulation_count=1,
                            scope={"topic": "u", "restrictions": ["narrow"]}))
    path = tmp_path / "claim_tree.json"
    he.save_tree(tree, path)
    loaded = he.load_tree(path)
    assert set(loaded.claims) == set(tree.claims)
    a = next(c for c in loaded.claims.values() if c.text == "a")
    assert (a.passed, a.failed, a.source_url) == (2, 1, "http://x")
    b = next(c for c in loaded.claims.values() if c.text == "b")
    assert b.reformulation_count == 1
    # missing file -> fresh tree
    assert len(he.load_tree(tmp_path / "nope.json").claims) == 0


def test_corroboration_heuristic():
    pos = "We demonstrate that calibration improves accuracy by 18% on agent benchmarks"
    cor = "We confirm and validate that calibration improves accuracy on agent benchmarks"
    con = "Calibration fails to improve accuracy and agents underperform benchmarks"
    unrel = "Quantum chromodynamics lattice results for meson spectra"
    assert he.corroboration(pos, cor) == 1
    assert he.corroboration(pos, con) == -1
    assert he.corroboration(pos, unrel) == 0


def test_an_abstract_that_takes_no_side_casts_no_vote():
    """Enough shared words used to count as a vote for the claim on their own."""
    claim = "We show that calibration improves accuracy on agent benchmarks"
    neutral = "Calibration accuracy on agent benchmarks"
    mixed = "Calibration on agent benchmarks: accuracy can improve, however slowly"
    doubtful_claim = "Calibration does not improve accuracy on agent benchmarks, unable to help"
    assert he.corroboration(claim, neutral) == 0
    assert he.corroboration(claim, mixed) == 0  # one cue each way
    assert he.corroboration(doubtful_claim, neutral) == 0  # used to be a vote against


def test_full_dry_run_main(topics, workspace, monkeypatch):
    cfg = workspace / "topics.json"
    cfg.write_text(json.dumps({"topics": topics}))
    rc = he.main(["--config", str(cfg), "--dry-run", "--max-per-topic", "3",
                  "--data-dir", str(workspace / "data"),
                  "--hypotheses-dir", str(workspace / "hypotheses"),
                  "--sample", str(SAMPLE)])
    assert rc == 0
    assert (workspace / "data" / "engine_report.md").exists()
    assert (workspace / "data" / "claim_tree.json").exists()
    # idempotent second run: no new findings
    rc = he.main(["--config", str(cfg), "--dry-run",
                  "--data-dir", str(workspace / "data"),
                  "--hypotheses-dir", str(workspace / "hypotheses"),
                  "--sample", str(SAMPLE)])
    assert rc == 0
    assert len(he.read_jsonl(workspace / "data" / "findings_log.jsonl")) == 5


def test_endogenous_candidates_cannot_fire(workspace):
    """The residual is |beta_confidence - 0.5|, so beta_confidence is not exogenous.

    Regression for the engine's first live run, which reported pearson_r = 1.0 on two
    topics because the 'confidence_trend' candidate was the residual's own source
    variable and every claim sat on one side of 0.5.
    """
    hidden = workspace / "data" / "hidden_variables.jsonl"
    tree = he.DependencyTree()
    # every claim passes, so beta_confidence > 0.5 and |conf - 0.5| is affine in conf
    for i in range(8):
        tree.add_claim(he.Claim(text=f"c{i}", falsification="x",
                                passed=i + 1, failed=0, scope={"topic": "t"}))
    findings = [{"date": "2024-01-01", "topic": "t", "source": "arxiv"}]
    suggestions = he.stage_hidden(tree, findings, hidden)
    named = {s["suggested_variable"] for s in suggestions}
    assert not any("confidence_trend" in n for n in named), (
        "confidence_trend is derived from beta_confidence and must never be offered "
        "as exogenous evidence"
    )
    assert not any("claim_outcomes" in n for n in named)


def test_constant_candidate_series_is_skipped():
    """A constant series has undefined Pearson r; it must not be treated as r = 0."""
    assert he.pearson_r([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) == 0.0


def test_new_hypothesis_marker_fires_once_not_every_run(topics, workspace):
    """'NEW HYPOTHESIS' must mean newly crossed, not merely above threshold.

    Without this the condition stays true forever once met and the workflow opens an
    identical issue every scheduled run -- observed live as issues #8 and #10, same
    title, same two topics, 11 minutes apart.
    """
    unknown = workspace / "data" / "unknown_journal.jsonl"
    hidden = workspace / "data" / "hidden_variables.jsonl"
    announced = workspace / "data" / "announced_topics.json"
    tree = he.DependencyTree()
    for i in range(4):
        tree.add_claim(he.Claim(text=f"survivor {i}", falsification="f",
                                measured_passed=5, scope={"topic": topics[0]["name"]}))

    first = he.stage_consolidate(tree, topics, unknown, hidden,
                                 workspace / "hypotheses", announced)
    assert topics[0]["name"] in first["new_hypotheses"]
    assert announced.exists()

    second = he.stage_consolidate(tree, topics, unknown, hidden,
                                  workspace / "hypotheses", announced)
    assert second["new_hypotheses"] == [], (
        "the same topic must not be announced twice; it is established, not new"
    )
    body = (workspace / "hypotheses" / f"{he.slugify(topics[0]['name'])}.md").read_text()
    assert "established" in body and "NEW HYPOTHESIS" not in body
