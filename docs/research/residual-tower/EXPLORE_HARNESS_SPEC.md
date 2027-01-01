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

Source: Perplexity review of 2026-11-20 (unsalted hashes can be guessed); scope set by
Kimi's response, item 5,
`../review2-harness-run/REVIEW_RESPONSE_2026-11-21_perplexity_kimi.md`. Drafted by
Perplexity (Claude family, same as the harness builder; exposed: read the harness, the
commitments and the tower source). Reviews taken in, all HOLD and all on PR #77: GPT-6
Codex at af4ecc3 and 2482459, Kimi K3.2 Flash at ab9e8a1. This revision has not been
re-reviewed.

### The gap

`sealed:` and `expected/commitments.json` are plain sha256 of the output. Anyone who
can list the plausible outputs can hash each one and compare.

OBSERVED, 2026-12-31, on the filed commitments: `quarter-tie`, `third-nondyadic` and
`pi-approx` were each recovered from their hash, from at most 167,042 candidates per
probe, in under 10 s each, with the two encoder functions disabled. The list used the
public output format, the public grid, and the two L0 codes nearest the input. The
recovered outputs are not printed here. Not reproduced by either reviewer.

### Scope: which items get salt

| item | seal | this section covers |
|---|---|---|
| the seven RUNNABLE probes at the current pin | `sealed:` (unchanged) | Nothing changes. Public code gives the output and the hashes are already in git history, so salt would hide nothing. |
| `held_answer_probes` (slot VOID) | `sealed2:` | Seal and protocol. |
| `planted_defect` known-answer records | `sealed2:`, role `expected` only | The seal only. |

Rule: salt an item only if its answer cannot be derived from public files. Salt does not
turn a derivable probe into a held one.

Cost of salting: unsalted seals can be compared by anyone. OBSERVED: the 7 Kimi (L2) and
7 Claude (L1) BLIND seals in `../review2-harness-run/records_after_kimi_run.jsonl` all
equal the commitments, from hashes alone. Salted seals lose that until the reveal.

Planted defects: this amends `../deviations/PLANTED_DEFECT_SPEC.md` §4, step 3 (`sealed:`
becomes `sealed2:`) and nothing else. The seeder seals the known-answer record, so the
runner never needs the seed id (§7 there). Runs, arms, label conditions, second-family
verification and catch / near-miss / false-alarm scoring stay under that spec. The
equality comparison below is not used for them: two wordings of one catch are not equal
strings. The sealed text is `canonical` of the known-answer record, with the fields that
spec defines (§4, step 1, plus §12 A2 and A3).

OPEN in that spec, found by GPT and checked against its §1-§13; each needs its own dated
addition there before planted seeds are sealed. They do not block held-answer probes.

- Where the known-answer verifier's identity, decision and evidence are kept. §13 A2
  covers who judges a finding, not who verified the seed.
- A reconciled count of seeds verified, excluded, revealed and later invalidated. §12 and
  §13 say which seeds leave the denominator, not that the totals must add up.
- What happens to published rates when a known answer is found wrong after scoring.

### Construction

An *opening* is exactly these six string fields; the seal is its hash:

```
sealed2:<sha256 hex of canonical({
    "scheme":  "explore-harness/sealed2",
    "role":    "expected" | "record" | "validation",
    "subject": <see below>,
    "item":    <item id>,
    "nonce":   <64 lowercase hex characters>,
    "output":  <the verbatim text being sealed>
})>
```

- `canonical` is the harness's existing function (sorted keys, fixed separators, ASCII).
- `nonce` = `secrets.token_hex(32)`: 256 random bits, fresh for every seal.
- `subject` for a held probe = `<pin_key>|probe=<sha256 of the probe definition>`.
  `pin_key` alone covers the tower and the stack, not the probe's input or output format.
  For a planted defect, `subject` = the carrier's sha256.
- An opening with a missing, extra or non-string field, another `scheme`, or a malformed
  nonce is refused.
- Openings are never in the repository, an issue, a PR, or a chat that a runner can read,
  until the reveal.
- Commitments go to `expected/commitments_v2.json`. `commitments.json` is not edited.

Cryptographic review: Kimi agrees the answer is hidden while the nonce is secret and
fresh, and that a seal cannot be changed or moved to another `role`, `subject` or `item`.
This is computational, and it covers the hash only, not the people around it.

### Protocol for held-answer probes

Claude is the **custodian** (owner decision, 2026-12-31): it prepares the expected
opening and keeps the register. The owner stores all openings. The custodian never needs
the runners' openings before the reveal.

Families are counted by model maker, not by app: Perplexity running Claude is Claude. For
each item, the families of the answer's author, the custodian and the validator are
**exposed**, and no session of an exposed family runs BLIND on it. So Claude never runs
BLIND on a held item. The *author* is whoever produced the expected answer.

1. VALIDATE. A validator from a family other than the author's works out the answer
   without seeing the expected one, and seals it, role `validation`, before any
   comparison. Its sealed text is `canonical({"answer": ..., "working": ...})`. The
   custodian compares the answers. This is stricter than `PLANTED_DEFECT_SPEC.md` §4,
   step 2, where the verifier sees the known answer.
2. COMMIT. Refused if validation is missing or differs; a difference is logged as
   `not_committed`, so trying validators until one agrees stays visible, and every
   validator tried counts as exposed. Otherwise one
   register entry holds the expected seal, the validation seal, time and outcome, the
   subject, author, custodian, validator and method, the exposed families, and the planned
   runners, one per family. The list is then fixed. A later addition or a corrected answer
   needs a new item with a new id.
3. BLIND. The order to each runner names the git commit holding the register entry. The
   runner seals its output with its own nonce, the record is committed, and the opening
   goes to the owner privately, labelled with the record's `run_id`. One BLIND record per
   family per item, including a VOID one. `notes` states how many attempts were made.
4. REVEAL. The owner orders it once every planned runner has committed or has a recorded
   disposition, with at least one BLIND record (below). The expected and validation openings and every runner opening are
   published, runner openings keyed by `run_id`. The item is then **spent**: no later run
   on it is BLIND.
5. REVIEW. Only now are outputs compared, and anyone can do it. Every BLIND record on the
   item gets exactly one row, including those whose opening is missing. A non-Claude family
   recomputes all of it and logs `recomputed` with its family and outcome. If it
   disagrees, both results are published and the rows that differ are `unresolved` until
   the cause is found. Until it is done, the table says "not independently recomputed".

No match or mismatch is given to anyone before step 4. An early answer would confirm or
rule out a guess, and a 2-bit answer falls in at most 4 tries.

| case at REVIEW | `status_tag` | `diff` |
|---|---|---|
| both seals open in the right role, subject and item; outputs equal | OBSERVED | `[]` |
| same, outputs differ | OBSERVED | `["output mismatch"]` |
| opening missing, does not open, wrong role / subject / item, or nonce reused | VOID | `void`; reason in `notes` |
| the runner's own record is VOID | VOID | `void`; the runner's reason in `notes` |
| that family was exposed before its record, or the timing is unknown | VOID | `void`; reason in `notes` |
| the expected or validation opening is missing or does not open, or the two answers differ | VOID for every record on the item | `void`; reason in `notes` |

**Register**: `runs/held_items.jsonl`, append-only, public, no answers and no nonces.
Events: `not_committed`, `committed` (step 2), `exposed`, `disposition`, `revealed`,
`recomputed`, `correction`, `cancelled`, `disclosed`. Each carries its time, the item and
who recorded it. No event replaces an earlier one.

**Disposition**: a planned runner that will not commit is recorded by the owner as
`withdrawn` or `unavailable`, with the reason. It is allowed only if that family has no
BLIND record on the item. It gets no REVIEW row. It is final: that family cannot then run
BLIND on the item, and a second disposition for it is refused. A recorded disposition
releases the reveal (owner decision, 2026-12-31); a runner that is only silent, with
nothing recorded, still blocks it.

**No runs at all** (owner decision, 2026-12-31): a reveal needs at least one BLIND record.
If every planned runner has a disposition and there are none, the item is logged
`cancelled`, not `revealed`. It has no results table and takes no later run, and its
answer stays sealed. The owner may separately order the answer published; that is logged
as `disclosed` and makes the item spent.

**Later exposure**: an `exposed` event names the family, whether it is `by_role` (this
section's family rule) or `direct` (someone in that family saw the answer), and whether it
came before the family's record, after it, or at an unknown time. Before or unknown makes
that record VOID. After leaves it standing.

**Correction**: a fault found after REVIEW is logged as a `correction` naming the `run_id`,
the old result, the new one and the reason. The original row stays and the counts are
published again beside the old ones. If the expected answer itself was wrong, every row on
the item is corrected to VOID.

**Counts**, published with every result:

```
planned = blind + withdrawn + unavailable
blind   = match + mismatch + void + unresolved
```

A table whose counts do not add up this way is not published.

### Changes a build would make

- `is_sealed()` accepts `sealed2:<64 lowercase hex>`. Today it does not (OBSERVED).
- A held item's BLIND record with status OBSERVED must carry `sealed2:`. Today OBSERVED
  with `raw_output` = `void` is accepted (OBSERVED). A record with
  status VOID must carry `void`, so it cannot leak an output.
- New COMMIT path, with the step 2 refusals, writing only `commitments_v2.json` and the
  register. `cmd_commit_expected()` stays as it is for `sealed:` items.
- BLIND on a held item checks the register at the start and again at append: refuses an
  exposed or unplanned family, a spent item, a second record, and a seal already in use.
  It reads the register only, never `expected/`.
- New REVIEW path for held items, run after the reveal, reading `commitments_v2.json` and
  recording its sha256. `review_records()` and `compare()` stay for `sealed:` items.
- Any openings path inside the repository is refused, using `outside_repo()`.
- Register events beyond COMMIT (disposition, exposure, recompute, correction) each refuse
  a missing field, and refuse to replace an earlier event.
- Records keep their 19 fields. Existing records are not rewritten.

### Acceptance tests for a build

"Model" = passed on 2026-12-31 in an in-memory model of these rules, posted on PR #77.
That is not a harness run; no test has been run on a build. S20-S40 come from the GPT
review, S41 from switching off each rule in the model in turn. They check that a record
exists and is consistent, not that people or models behaved as it says.

| id | test | status |
|---|---|---|
| S1 | same output, two nonces: seals differ | model |
| S2 | same output: OBSERVED, `[]` | model |
| S3 | unequal output on a held probe: OBSERVED, mismatch | model |
| S4 | wrong nonce: VOID, not mismatch | model |
| S5 | changed item, subject or role: seal differs | model |
| S6 | nonce empty, 63 or 65 long, uppercase, non-hex or non-string: refused | model |
| S7 | guess list with the answer: not found without the nonce, found with it | model |
| S8 | held BLIND record, status OBSERVED, with `sealed:`, `void` or plain output: refused. Status VOID with anything but `void`: refused | model |
| S9 | openings path inside the repository: refused | not run |
| S10 | records already in `runs/` are byte-identical and still validate; `sealed:` items behave as before | not run |
| S11 | runner outstanding: reveal refused. Disposition after a BLIND record: refused. Every outstanding runner given a disposition, with at least one BLIND record: reveal allowed | model |
| S12 | author, custodian and every validator tried are exposed by COMMIT itself, then refused BLIND | model |
| S13 | spent item: BLIND refused, including a run started before the reveal and appended after | model |
| S14 | COMMIT refused if validation is missing, differs, or is by the author's family | model |
| S15 | second BLIND record by one family on one item: refused | model |
| S16 | opening for another item, subject or role: VOID at REVIEW. Wrong scheme or extra field: refused | model |
| S17 | copied runner seal, or the expected or validation seal reused as a record: refused | model |
| S18 | BLIND record with no opening at the reveal: gets a VOID row, not dropped | model |
| S19 | COMMIT and held REVIEW never read or write `commitments.json`; BLIND never opens `expected/` | not run |
| S20 | unplanned family, or an item with no COMMIT: refused BLIND | model |
| S21 | family with a disposition: refused BLIND | model |
| S22 | disposition not by the owner, of another kind, or with no reason: refused | model |
| S23 | second disposition for one family: refused, first one unchanged | model |
| S24 | planned list changed under the same item id: refused | model |
| S25 | corrected answer under the same item id: refused; under a new id: accepted | model |
| S26 | family exposed after COMMIT: refused at start and at append | model |
| S27 | REVIEW before the reveal: refused | model |
| S28 | match, mismatch and VOID records together: exactly one row each | model |
| S29 | expected opening missing or wrong: every record VOID, with the reason | model |
| S30 | disposition: in the counts, never a REVIEW row | model |
| S31 | counts add up; a missing or extra row: publication refused | model |
| S32 | held REVIEW records the sha256 of `commitments_v2.json` | not run |
| S33 | new records have the same 19 fields as existing ones | not run |
| S34 | recompute has a family and outcome; by Claude: refused; a difference: `unresolved`, both kept | model |
| S35 | published results carry the limits below | not run |
| S36 | zero BLIND records: `cancelled`, not `revealed`; no results table; BLIND refused. `disclosed` only on a cancelled item, only by the owner, once | model |
| S37 | exposure before, after and at an unknown time: VOID, stands, VOID; a correction keeps the original row | model |
| S38 | COMMIT without a validation seal: refused. At REVIEW, validation opening missing or its answer different: every record VOID | model |
| S39 | each runner order names the register commit | not run |
| S40 | register event with a missing or extra field: refused, so there is no field for an answer or a nonce. A second reveal: refused | model |
| S41 | planned list empty, naming a family twice, or naming an exposed family: COMMIT refused | model |

### What this does not establish

These limits are stated wherever held-item results are published.

- Coaching is not detected. If anyone gives a runner the answer, its run looks BLIND and
  the reveal shows a clean match. A match means equal values, not independent work.
- Family is declared, not verified. A runner that misstates it passes the checks.
- A runner that starts and never commits, or discards attempts and submits a later one, is
  not detected. The attempt count in `notes` is self-declared.
- A disposition shows that a runner did not commit. Its reason is the owner's statement.
- Validation is agreement between two families, and both can be wrong.
- "Append-only" is a convention. Rewritten git history would look consistent, except to
  someone who kept an earlier commit id. Step 3 gives every runner one.
- No slot is filled. `held_answer_probes` and `planted_defect` stay VOID.

### Owner decisions

- Custodian: DECIDED 2026-12-31, Claude.
- Openings: DECIDED 2026-12-31, on the owner's own device. PROPOSED: plus one private
  backup, since a lost nonce makes that seal VOID for good.
- Reveal: DECIDED 2026-12-31, once every planned runner has committed.
- Missing runner: DECIDED 2026-12-31, a recorded disposition releases the reveal.
- No runs at all: DECIDED 2026-12-31, the item is `cancelled`, not revealed.

Observer slots: null.
