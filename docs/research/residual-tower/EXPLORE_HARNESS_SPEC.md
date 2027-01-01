# EXPLORE_HARNESS_SPEC — explore/audit harness for residual-tower + snapshot-delta

**Status: PROPOSED · no code yet. Freeze lifted 2026-11-20 (Simulators 56a208e, FREEZE §6); code needs its own order.**
**Amended 2026-11-20 by chat Claude (L0): F1–F6, from uploaded copy sha256 1282196c…3368. Amendment log at the end.**
**Target path in Geometric-manifold-: `docs/research/residual-tower/EXPLORE_HARNESS_SPEC.md`.**
Read first: the repo's READING_PROTOCOL. Map, not prescription. Errors are data. Check it.

This document specifies a harness that does not exist yet. Anything written here
is a claim about a design, tagged PROPOSED, until a run says otherwise.

## Purpose

One stdlib script any AI can run to explore, audit, and re-audit the
residual-tower and snapshot-delta work, logging every mode. The harness never
decides what is true; it records what was run, by whom, at what stage, and what
came out.

## Modes

Non-hierarchical. Authority attaches to **mode + stage**, never to the runner.
A record's weight comes from what kind of run it documents and where that run
sits in the ladder — not from which model or human produced it.

| Mode | Semantics | Allowed status_tag values | May write expected? |
|---|---|---|---|
| BLIND | Run probes with no expected values shown; record raw output | OBSERVED, VOID | Never — field is the string `void` |
| REVIEW | Compare BLIND outputs to pinned expected snapshots; list diffs only | OBSERVED, VOID | No — reads expected, writes diffs, **no verdict key** |
| AUDIT | Re-derive each claim from source; tag every claim OBSERVED / DERIVED / PROPOSED with its source | OBSERVED, DERIVED, PROPOSED, VOID | No |
| SUGGEST | Propose new probes or claims; written as PROPOSED records, never applied by the harness | PROPOSED only | No |
| IMPLEMENT | **None by the harness.** Records with mode=IMPLEMENT are schema-invalid and must be rejected. Humans and other sessions act. | — | — |
| REVIEW-2 | Re-run by a *different model family* on the same pinned inputs; links to the run it confirms via `rerun_of` | OBSERVED, VOID | No |
| AUDIT-2 | Compare runs across families; agreement counted **once per `independence_level`** (multiple same-family confirmations of one probe at one level collapse to a single vote) | OBSERVED, DERIVED, VOID | No |

## Record format

One JSONL record per run, append-only, fsync before close. All fields required;
`void` is a value, not an omission.

| Field | Content |
|---|---|
| `run_id` | sha256 of the record's canonical JSON (sort_keys) with the `run_id` field removed, hex; `recorded_at` is inside the hash, so identical repeat runs get distinct ids |
| `mode` | one of the seven modes above |
| `runner_family` | model family or `human`; free text, declared, not verified |
| `runner_version` | version string as declared by the runner |
| `stack_level` | tower book level L0–L4 the run exercised (whole-stack runs record the finest level reached). **Not** the independence ladder. |
| `stack_spec` | `{top_range, levels, codes_per_level}` of the stack under test, plus `residual_tower.py` sha256 |
| `independence_level` | independence ladder L0–L4 as declared by the runner (L0 same session · L1 fresh session, same family · L2 different family · L3 + no exposure · L4 + a non-model check) |
| `recorded_at` | ISO 8601 timestamp, declared; set before `run_id` is computed |
| `harness_sha256` | sha256 of the harness script that wrote the record |
| `input_sha256s` | map of filename → sha256 for every input the run read |
| `commit` | repo commit of the code under test, or `void` when probing a pinned external specimen |
| `probe` | probe id from the probe table, or `ad_hoc:<sha256 of probe definition>` |
| `raw_output` | verbatim stdout/result blob |
| `expected` | sha256 of the pinned expected snapshot, or the string `void` in BLIND |
| `diff` | list of differences (REVIEW/REVIEW-2/AUDIT-2), else `void` |
| `status_tag` | from the mode's allowed set |
| `exposure` | list of files the runner saw *before* running (BLIND runs must show an empty expected-snapshot exposure) |
| `notes` | free text or `void` |
| `observer` | `{human_interest: void, ai_interest: void, divergence_note: void}` — slots stay void until an external party fills them |

## Canonical probe stack

All pinned probes run on `dyadic_stack(top_range=4, levels=5, codes_per_level=16)`
from `residual_tower.py`, levels named L0–L4. Reference pin at time of writing:
`residual_tower.py` sha256 `94fcd1e8679a6f65375f4034b00cd8a88f93c0bd14a39128eb47f6e85ece92d9`
(v0, 4-level demo stack — records from it are legal but carry `stack_level ≤ L3`;
cross-stack comparisons are AUDIT-2 business and must say so).

Expected snapshots live in a separate `expected/` file set, produced once per
pin, sha256-pinned, and **never shipped to a BLIND runner**. This doc names
probe inputs only; it does not print expected outputs.

## Probe start set

| id | input (exact) | exercises | state |
|---|---|---|---|
| `selftest` | `python3 residual_tower.py selftest` | the pinned traps (count 22: chat Claude sandbox run, 2026-11-20, L0, file sha256 = pin) | RUNNABLE on pin |
| `check-demo` | `check` on the shipped `demo_record.jsonl` | printed-vs-executed discipline | RUNNABLE on pin |
| `pi-approx` | 355/113 | multi-level decomposition; ESCAPE from L3 onward (on the 5-level stack that is L3 and L4) | RUNNABLE |
| `quarter-tie` | 1/4 | exact midpoint tie at L0 (resolves to the **lower** index) + edge-band cascade | RUNNABLE |
| `third-nondyadic` | 1/3 | non-dyadic rational; terminal residual nonzero; exactness holds | RUNNABLE |
| `gray-unit-step` | 1.0 and 3/2 (one L0 step apart) | index adjacency: codes must differ by exactly 1, lower value → lower index. (Name kept from the bridge's Gray-coded bands; the property under test is unit-step monotonicity.) | RUNNABLE |
| `carry-ripple` | 2 − 1/7232 and 2 | **input under review.** Intended: snap-up at a grid boundary (tower analogue of 0111→1000). Sandbox run (L0): both inputs take the same L0 code; they differ only from L3 down, so this pair exercises a fine-level deficit, not a coarse carry. 7232 matches the denominator of the pi-approx residual (DERIVED; no stated source for the choice). New value not chosen here. | RUNNABLE, purpose open |
| `linear-delta` | `add_delta(t, d)` vs full `encode_tower(t.value()+d)`, bit-identical | incremental update path | **BLOCKED — PROPOSED.** No incremental path exists in v0; this probe is its acceptance test if one is ever built. |
| `snapshot-delta-*` | pending | the snapshot-delta specimen lives in the gbcb bridge evidence folder, not yet pinned here | **NOT_RUN — PROPOSED.** Pin the artifact by sha256 first. |

## Exposure detection — VOID, source not located

An earlier addition (held-answer probes, a planted defect, REVIEW-2 of the probe
set, OWNER TODO) is named in session records but its text was not found in the
repo, on any branch, or in this copy. Not rewritten from memory. Slots:

| slot | state |
|---|---|
| `held_answer_probes` | VOID — source not located |
| `planted_defect` | VOID — source not located |
| `probe_set_review2` | VOID — source not located |
| `owner_todo` | VOID — source not located |

Until filled: `exposure` is self-declared only. A run whose exposure cannot be
checked cannot claim `independence_level` L3 or higher.

## Rules

1. Inputs are pinned by sha256. A run on unpinned inputs is VOID, not wrong.
2. The harness never edits source files. Runs are read-only; records go to a
   separate `runs/` directory.
3. `void ≠ pass`. A VOID record is a measurement about the run, not a verdict
   about the code.
4. A mismatch is data. It is recorded, never hidden, never repaired in place.
5. Same-family repeat runs add exposure records, not authority. Cross-family
   agreement is counted once per ladder level (AUDIT-2 dedupe).

## Report format

Per item: OBSERVED / not run, plus the source of each claim (probe id, run_id,
or `void`). The report prints what is missing before what is supported, in the
study-aperture convention. It gives no quality score and no verdict on whether
residual-tower is right.

## What this is not

- Not a benchmark and not a leaderboard; runner hierarchy is explicitly denied.
- Not a certification of residual_tower.py; it is a way to keep re-checking it.
- Not an implementation. IMPLEMENT mode does not exist here on purpose.

## Known gaps (as proposed)

- The `linear-delta` probe blocks on an unbuilt code path; do not "resolve" this
  by writing the path inside the harness.
- Snapshot-delta probes need their artifact pinned into this repo first.
- The v0 demo stack has 4 levels; the canonical probe stack has 5. Records
  carry it in `stack_spec`.
- Exposure detection is VOID (see section); exposure is self-declared until it is filled.
- `carry-ripple` input is under review.

## Amendment log

| id | change | source |
|---|---|---|
| F1 | `ladder_level` split into `stack_level` (tower) and `independence_level` (ladder); AUDIT-2 dedupe keys on `independence_level` | label collision: one label, two measurands |
| F2 | `stack_spec` field | known-gaps line required it; record table lacked it |
| F3 | `recorded_at`, `harness_sha256` | identical runs collided on `run_id`; no time or harness pin |
| F4 | exposure-detection section, VOID | addition not located |
| F5 | dyadic_stack L0 = [−4, 4), step 1/2 (residual_tower.py lines 94–102, Book lines 64–91) → quarter-tie is a tie, gray-unit-step is one step; pi-approx wording; carry-ripple under review | chat Claude sandbox run, L0, sha256 94fcd1e8… = pin |
| F6 | selftest count 22, sha256 94fcd1e8… | same run; source stated in the probe row |

Probe outputs from that sandbox run are not printed here. Any reader who saw the
chat session that produced this amendment is exposed and is not BLIND.

## Addition 2026-11-20: raw_output is sealed in committed records

Dated addition, appended; the text above is unchanged (sha256 of the file before
this addition: `fada7cb0fa8726a6b03bad5a5ae13866ab9cb12893701b45aca6ed73317e4f7c`, at d6d1eda).

- In a public repository, `raw_output` in a committed record is
  `sealed:<sha256 of the canonical output>`, or `void`. The harness refuses to
  append a record with plain output.
- Reason: BLIND runners read the repository. A plain `raw_output` in `runs/`
  shows a later BLIND runner the outputs that `expected/` holds only as hashes.
- The full records (plain `raw_output`) are written to a sealed file outside the
  repository. The outputs are deterministic for a pinned input, so that file can
  be regenerated.
- REVIEW compares the sealed hash to the commitment in `expected/`.
- Plain text appears only at the reveal step, which is a separate, later step.
- `runner_version` may be `void`; the reason is then stated in `notes`.

Exposure note: branch `claude/explore-harness` @ 4d79e45 (PR #34, closed unmerged)
holds plain outputs in `runs/records.jsonl`. Any reader of that branch is exposed
and is not BLIND.

Source: owner order, 2026-11-20 (the first order asked both that plain outputs not
be committed and that the records be committed; see Simulators FIRING_LOG FL09).

## Addition 2026-11-20 (second): what the seal does for deterministic probes

Dated addition, appended; the text above is unchanged.

For deterministic probes the seal blocks reading, not deriving; REVIEW-2 of them
measures reproducibility across runner, machine and environment. Exposure is
load-bearing in AUDIT and SUGGEST.

Source: owner order, 2026-11-20.

## Addition 2026-12-31: salted commitments (`sealed2`) for held items (PROPOSED, not built)

Dated addition, appended; the text above is unchanged (sha256 of the file before
this addition: `46e295b6a1c4fe84314eb0495cd3c35da11c3ca6b6887ea0033704fe1a9db62f`,
at cd1d102). Status: PROPOSED. No code; the build needs its own order.

Source: Perplexity review of 2026-11-20 (Claude family, unsalted hashes can be
guessed); scope set by Kimi's response, item 5,
`../review2-harness-run/REVIEW_RESPONSE_2026-11-21_perplexity_kimi.md`.
Drafted by Perplexity (Claude family, same family as the harness builder; exposed:
read the harness, the commitments and the tower source). Partly reviewed: GPT-6 Codex
(OpenAI GPT family), at af4ecc3, HOLD, relayed by the owner and posted on PR #77. Its
findings on the custodian and on missing tests are taken in below. The construction was
not certified and is OPEN.

### The gap

`sealed:` and `expected/commitments.json` are plain sha256 of the output. Anyone who
can list the plausible outputs can hash each one and compare.

OBSERVED, 2026-12-31, on the filed commitments: `quarter-tie`, `third-nondyadic` and
`pi-approx` were each recovered from their hash, from a list of at most 167,042
candidates per probe, in under 10 s each. The two encoder functions were disabled
during the run. The list used the public output format, the public grid, and the two
L0 codes nearest the input. The recovered outputs are not printed here.

### Scope: which items get salt

| item | seal | why |
|---|---|---|
| the seven RUNNABLE probes at the current pin | `sealed:` (unchanged) | The output can be had by running the public code, and the unsalted hashes are already in git history. Salt would hide nothing. |
| `held_answer_probes` (slot VOID) | `sealed2:` required | The seal is the only barrier, if the answer is not derivable. |
| `planted_defect` known-answer records (`../deviations/PLANTED_DEFECT_SPEC.md` §4, step 3) | `sealed2:` required | Same; some fields have few values (class, carrier). |

Rule: salt an item only if its answer cannot be derived from public files. Salt does
not turn a derivable probe into a held one.

Cost, and the reason not to salt everything: unsalted seals can be compared by anyone.
OBSERVED: the 7 Kimi (L2) and 7 Claude (L1) BLIND seals in
`../review2-harness-run/records_after_kimi_run.jsonl` all equal the commitments, and
this is checkable from hashes alone. Salted seals lose that until the reveal.

### Construction

```
sealed2:<sha256 hex of canonical({
    "scheme":  "explore-harness/sealed2",
    "role":    "expected" | "record",
    "subject": <pin_key for a probe; carrier sha256 for a planted defect>,
    "item":    <probe id or seed id>,
    "nonce":   <64 lowercase hex characters>,
    "output":  <the verbatim text being sealed>
})>
```

- `canonical` is the harness's existing function (sorted keys, fixed separators, ASCII).
- `nonce` = `secrets.token_hex(32)`: 256 random bits, one fresh nonce per seal, never
  reused and never derived from a seed, a date or the item id.
- `role`, `subject` and `item` are inside the hash, so a seal cannot be moved to another
  item, pin or role.
- An *opening* is `{role, subject, item, nonce, output}`. Openings are kept outside the
  repository. No nonce, and no plain output, is committed before the reveal.
- New commitments go to `expected/commitments_v2.json`. `commitments.json` is not edited.

Cryptographic review of this construction: OPEN. The prototype shows that it behaves as
written; it does not show that it is secure.

### Protocol

The **custodian** holds the expected openings. The custodian is exposed and cannot be a
BLIND runner on those items.

Custodian: **Claude** (owner decision, chat, 2026-12-31: Claude organizes, the others do
the research). Conditions, PROPOSED:

- One named Claude session or project does the custody work. It runs no probes on held
  items.
- The openings file is stored by the owner, outside the repository. A Claude session can
  end or lose its context, and a lost nonce makes that seal VOID for good.
- BLIND runs on held items that are meant to count as cross-family come from non-Claude
  families. Family is the model, not the app: Perplexity running Claude is Claude.
- A Claude session that never saw the openings may still run BLIND, at L1 at most, with
  the shared family stated in `exposure`.
- Claude built the harness and now also holds the answers. So a non-Claude family
  recomputes every seal and every REVIEW diff at the reveal.

Recomputing shows that the comparison is reproducible. It does not show that the expected
answer is right, so that is checked separately, and first:

0. VALIDATE (PROPOSED, from the GPT review). Before COMMIT, a validator from a family other
   than the answer's author works out the answer without seeing the expected one; the two
   are then compared. Differ or not checked: the item is not committed. The validator is
   then exposed and cannot run BLIND on that item. For planted defects this is the
   second-family check already in `PLANTED_DEFECT_SPEC.md` §4, step 2.
1. COMMIT. The custodian commits the `sealed2:` values and the list of planned runners
   before any run.
2. BLIND. The runner seals its output with its own fresh nonce, commits the record, and
   only then sends its opening to the custodian. Its own nonce matters: an unsalted
   record would let the next runner guess from it.
3. REVIEW. The custodian recomputes both seals, then compares the two plain outputs.
   The REVIEW record lists diffs only, with no nonce and no plain text.
4. REVEAL. The owner orders it, per item, once every planned runner has committed or has
   a recorded disposition (below). All openings for the item are published and anyone can
   recompute steps 1-3. The item is then
   **spent**: no later run on it can be BLIND.

| case at REVIEW | `status_tag` | `diff` |
|---|---|---|
| both seals open, outputs equal | OBSERVED | `[]` |
| both seals open, outputs differ | OBSERVED | `["output mismatch; reveal pending"]` |
| a seal does not open, or subject/item differ | VOID | `void`; reason in `notes` |
| a nonce is lost | VOID, permanently for that seal | `void`; reason in `notes` |

If an expected answer is found wrong after COMMIT, the item is VOID. The commitment is not
replaced; a corrected answer is a new item with a new id.

**Item register** (PROPOSED): `runs/held_items.jsonl`, append-only, public, no answers and
no nonces. One line per event, each with the item id and a date:

| event | content |
|---|---|
| `validated` | validator and family, `agree` / `differ`, method |
| `committed` | the seal, the planned runners |
| `exposed` | a participant who has seen the answer: author, custodian, validator, or anyone who declares it |
| `disposition` | a planned runner who will not commit: `withdrawn` or `unavailable`, with the reason. Recorded by the owner; not a mismatch and not a pass. A replacement is a new planned runner, added before the reveal. |
| `spent` | the item was revealed |

One REVIEW per runner per item. Each match/mismatch answer confirms or rules out one
guess, so repeated tries would bring the guessing attack back through the custodian.

### Changes a build would make

- `is_sealed()` accepts `sealed2:<64 hex>`. Today the validator refuses it (OBSERVED).
- `validate_record()` refuses an unsalted `sealed:` for an item marked held.
- REVIEW for held items takes two openings files and compares outputs. The existing
  `compare()` stays as it is for `sealed:` items.
- Any openings path inside the repository is refused, using `outside_repo()`.
- BLIND on a held item reads the register and refuses a participant listed as `exposed`, an
  item marked `spent`, and an item with no `validated: agree` line.
- The record keeps its 19 fields. Existing records stay valid and are not rewritten.

### Acceptance tests for a build

Construction and comparison (S1-S7) passed in a throwaway prototype outside the
repository, 2026-12-31. S8-S14 need the build and are not run.
S11-S14 come from the GPT review.

| id | test | prototype |
|---|---|---|
| S1 | same output, two nonces: seals differ | pass |
| S2 | both open, same output: `[]` | pass |
| S3 | planted wrong output: mismatch | pass |
| S4 | planted wrong nonce: VOID, not mismatch | pass |
| S5 | changed item, subject or role: seal differs | pass |
| S6 | empty, short or non-hex nonce refused | pass |
| S7 | guess list that contains the answer: found if unsalted (control), not found if salted, found again once the nonce is given | pass |
| S8 | unsalted seal on a held item refused | not run |
| S9 | openings path inside the repository refused | not run |
| S10 | all records already in `runs/` still validate | not run |
| S11 | planned runner withdraws: reveal refused until a disposition is recorded, then allowed; the runner counts as neither match nor mismatch | not run |
| S12 | participant listed as `exposed`: BLIND refused | not run |
| S13 | item marked `spent`: BLIND refused | not run |
| S14 | answer validation and REVIEW comparison are separate entries; a REVIEW `[]` does not create or replace a `validated` line | not run |

### What this does not establish

- It does not detect exposure. A runner shown the answer another way still looks BLIND.
  S12 catches listed exposure only.
- A seal does not show that an expected answer is right, only that it was not changed after
  the commit. Validation is agreement between two families, and both can be wrong.
- Until the reveal, REVIEW results on held items rest on the custodian's word. A false
  report shows at the reveal, and only if the reveal happens.
- The exposure and reveal limits above are stated wherever held-item results are published.
- No slot is filled. `held_answer_probes` and `planted_defect` stay VOID.

### Owner decisions

- Who is the custodian? DECIDED 2026-12-31: Claude (see Protocol).
- Where is the openings file kept? DECIDED 2026-12-31: on the owner's own device. PROPOSED:
  plus one private backup, since a single lost copy makes every seal in it VOID.
- When are items revealed? DECIDED 2026-12-31: once every planned runner has committed.
  The list of planned runners is written down at COMMIT, so "every" has a fixed meaning.
  PROPOSED, needs the owner's yes: a planned runner with a recorded disposition no longer
  holds up the reveal.

Observer slots: null.
