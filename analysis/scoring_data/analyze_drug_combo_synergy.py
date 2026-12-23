# %% [markdown]
# Experimental drug-combo synergy
#
# Finds two-drug treatments among the 18 constant drug nodes of the base
# model, keeps rows whose observed node is apoptosis or the proliferation
# family, and builds the untreated / A / B / A+B quadruple in the same
# culture and cell line.
#
# Ranking uses comparative statements among the four members, absolute
# values when both sides are numeric, and transitive closure inside the
# quadruple. Better means higher apoptosis or lower proliferation.
#
# Classification:
# - **synergy**: combo known better than at least one of the other three,
#   and not known to be the same as or worse than any of them
# - **no synergy**: combo known to be the same as or worse than any of them
# - **undetermined**: otherwise
#
# Cross-study disagreement uses any-block: any same/worse evidence makes
# the quadruple no synergy and flags a conflict.
#
# Each `(cell_line, culture, culture_notes, pair)` studied for at least one
# phenotype is also placed in one of: synergy in at least one phenotype;
# unknown in both; or the rest. An unstudied phenotype counts as undetermined.
#
# Loads column layout from `case_study/breast_cancer/config.json`. Console
# output is written under `analysis/scoring_data/logs/analyze_drug_combo_synergy/`.

# %%
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import pandas as pd

from boolmore.io.load import load_json_config, load_primes
from boolmore.io.nav import import_NAV_exps
from boolmore.io.paths import project_root
from boolmore.outcome import ComparativeOutcome
from boolmore.run_setup import _nav_column_kwargs
from boolmore.types import Assignment


class Tee:
    """Write to stdout and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


# %%
REPO = project_root()
CONFIG_PATH = REPO / "case_study" / "breast_cancer" / "config.json"
LOG_DIR = Path(__file__).resolve().parent / "logs" / "analyze_drug_combo_synergy"
LOG_DIR.mkdir(parents=True, exist_ok=True)
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = LOG_DIR / f"analyze_drug_combo_synergy_{STAMP}.log"
_log_file = open(LOG_PATH, "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log_file)

config = load_json_config(CONFIG_PATH)
DATA = (REPO / config["data"]).resolve()
BASE = (REPO / config["base"]).resolve()
nav_kwargs = _nav_column_kwargs(config)

print(f"config: {CONFIG_PATH}")
print(f"data:   {DATA}")
print(f"base:   {BASE}")
print(f"log:    {LOG_PATH}")

primes = load_primes(BASE)
all_exps = import_NAV_exps(DATA, node_names=list(primes), **nav_kwargs)
by_id = {e.id: e for e in all_exps}

PHENOTYPE_BASES = ("Apoptosis", "Proliferation")
ROLES = ("none", "A", "B", "AB")
OTHER_ROLES = ("none", "A", "B")


def is_constant_off(node_primes) -> bool:
    off, on = node_primes
    return (not on) and any(len(cube) == 0 for cube in off)


DRUGS: tuple[str, ...] = tuple(
    sorted(node for node, node_primes in primes.items() if is_constant_off(node_primes))
)
DRUG_SET = frozenset(DRUGS)
N_PAIRS = len(DRUGS) * (len(DRUGS) - 1) // 2
N_QUADS_PER_CONTEXT = N_PAIRS * len(PHENOTYPE_BASES)

print(f"experiments: {len(all_exps)}")
print(f"constant-off nodes ({len(DRUGS)}): {', '.join(DRUGS)}")
print(
    f"theoretical quadruples per context: {N_QUADS_PER_CONTEXT} "
    f"(C({len(DRUGS)},2)={N_PAIRS} pairs x {len(PHENOTYPE_BASES)} phenotypes)"
)
if len(DRUGS) != 18:
    print(f"warning: expected 18 constant-off drug nodes, found {len(DRUGS)}")


# %% [markdown]
# ## Helpers

# %%
_PROLIF_RE = re.compile(r"^Proliferation(?:_\d+)?$")


def phenotype_of(observed: str) -> str | None:
    """Return ``Apoptosis`` / ``Proliferation`` for phenotype family names."""
    if observed == "Apoptosis" or re.fullmatch(r"Apoptosis_\d+", observed):
        return "Apoptosis"
    if observed == "Proliferation" or _PROLIF_RE.fullmatch(observed):
        return "Proliferation"
    return None


def context_of(exp) -> tuple[str, str, str]:
    """Culture, culture notes, and cell line from experiment metadata."""
    meta = exp.metadata
    return (
        (meta.get("Culture") or "").strip(),
        (meta.get("Culture notes") or "").strip(),
        (meta.get("Cell line") or "").strip(),
    )


def fmt_context(ctx: tuple[str, str, str]) -> str:
    culture, notes, cell = ctx
    notes_s = notes or "-"
    return f"{cell} | {culture} | {notes_s}"


def intervention_map(asn: Assignment) -> dict[str, int]:
    return dict(asn)


def exact_drugs(asn: Assignment, drugs: frozenset[str]) -> tuple[str, ...] | None:
    """Return sorted drug names if ``asn`` is exactly those drugs set to 1."""
    if not asn:
        return tuple()
    mapping = intervention_map(asn)
    if any(node not in drugs or value != 1 for node, value in mapping.items()):
        return None
    return tuple(sorted(mapping))


def numeric_outcome(outcome) -> float | None:
    if isinstance(outcome, bool):
        return None
    if isinstance(outcome, (int, float)):
        return float(outcome)
    return None


def unique_numeric(values: Sequence[float]) -> float | None | str:
    """Return the shared number, ``None`` if empty, or ``conflict``."""
    if not values:
        return None
    uniq = {float(v) for v in values}
    if len(uniq) == 1:
        return next(iter(uniq))
    return "conflict"


# %% [markdown]
# ## Collect phenotype rows and double-drug seeds

# %%
pheno_exps = []
for exp in all_exps:
    pheno = phenotype_of(exp.observed)
    if pheno is None:
        continue
    pheno_exps.append(exp)

print(f"apoptosis / proliferation rows: {len(pheno_exps)}")

# Entity = (context, intervention, phenotype family)
entity_exps: dict[tuple, list] = defaultdict(list)
for exp in pheno_exps:
    entity_exps[(context_of(exp), exp.intervention, phenotype_of(exp.observed))].append(
        exp
    )

double_rows = []
for exp in pheno_exps:
    drugs = exact_drugs(exp.intervention, DRUG_SET)
    if drugs is not None and len(drugs) == 2:
        double_rows.append(exp)

print(f"exact two-drug apoptosis/proliferation rows: {len(double_rows)}")

quad_keys: set[tuple[tuple[str, str, str], tuple[str, str], str]] = set()
for exp in double_rows:
    pair = exact_drugs(exp.intervention, DRUG_SET)
    assert pair is not None and len(pair) == 2
    quad_keys.add((context_of(exp), pair, phenotype_of(exp.observed)))

contexts = sorted({ctx for ctx, _pair, _pheno in quad_keys})
pairs_studied = sorted({pair for _ctx, pair, _pheno in quad_keys})
pair_contexts = sorted({(pair, ctx) for ctx, pair, _pheno in quad_keys})

print(f"contexts with a two-drug phenotype row: {len(contexts)}")
print(f"unique drug pairs studied: {len(pairs_studied)}")
print(f"unique (pair, context) combinations: {len(pair_contexts)}")
print(f"phenotype quadruples: {len(quad_keys)}")


# %% [markdown]
# ## Rank each quadruple and classify synergy

# %%
@dataclass
class QuadResult:
    context: tuple[str, str, str]
    pair: tuple[str, str]
    phenotype: str
    member_ids: dict[str, list[int]]
    combo_vs: dict[str, str]
    classification: str
    conflict: bool
    conflict_notes: list[str] = field(default_factory=list)

    @property
    def present(self) -> dict[str, bool]:
        return {role: bool(self.member_ids[role]) for role in ROLES}


def role_intervention(pair: tuple[str, str], role: str) -> Assignment:
    a, b = pair
    if role == "none":
        return ()
    if role == "A":
        return ((a, 1),)
    if role == "B":
        return ((b, 1),)
    if role == "AB":
        return tuple(sorted(((a, 1), (b, 1))))
    raise ValueError(role)


def observed_higher_is_better(phenotype: str) -> bool:
    return phenotype == "Apoptosis"


def add_better(better: set[tuple[str, str]], winner: str, loser: str) -> None:
    if winner != loser:
        better.add((winner, loser))


def pair_conflicted(
    better: set[tuple[str, str]],
    same: set[frozenset[str]],
    left: str,
    right: str,
) -> bool:
    """True when a pair has incompatible same / ordered evidence."""
    ordered = (left, right) in better or (right, left) in better
    both_ways = (left, right) in better and (right, left) in better
    equal = frozenset((left, right)) in same
    return both_ways or (equal and ordered)


def close_relations(
    better: set[tuple[str, str]],
    same: set[frozenset[str]],
) -> None:
    """Transitive closure of better / same among the four roles.

    Conflicted pairs stay recorded for classification, but they are not used
    to infer further relations. That keeps a same-plus-ordered disagreement
    from collapsing the rest of the quadruple.
    """
    changed = True
    while changed:
        changed = False
        usable_better = [
            (winner, loser)
            for winner, loser in better
            if not pair_conflicted(better, same, winner, loser)
        ]
        usable_same = [
            pair
            for pair in same
            if len(pair) == 2 and not pair_conflicted(better, same, *tuple(pair))
        ]
        for winner, loser in usable_better:
            for winner2, loser2 in usable_better:
                if loser == winner2 and winner != loser2:
                    edge = (winner, loser2)
                    if edge not in better:
                        better.add(edge)
                        changed = True
        for pair in usable_same:
            x, y = tuple(pair)
            for winner, loser in usable_better:
                candidates = []
                if winner == x:
                    candidates.append((y, loser))
                if winner == y:
                    candidates.append((x, loser))
                if loser == x:
                    candidates.append((winner, y))
                if loser == y:
                    candidates.append((winner, x))
                for edge in candidates:
                    if edge[0] != edge[1] and edge not in better:
                        better.add(edge)
                        changed = True
            for other in usable_same:
                if pair & other:
                    union = pair | other
                    items = list(union)
                    for i, j in combinations(range(len(items)), 2):
                        fs = frozenset((items[i], items[j]))
                        if fs not in same:
                            same.add(fs)
                            changed = True


def relation_of_combo(better, same, other: str) -> str:
    flags = []
    if ("AB", other) in better:
        flags.append("better")
    if (other, "AB") in better:
        flags.append("worse")
    if frozenset(("AB", other)) in same:
        flags.append("same")
    if not flags:
        return "unknown"
    if len(flags) == 1:
        return flags[0]
    return "conflict:" + "+".join(flags)


def classify_quad(combo_vs: dict[str, str]) -> tuple[str, bool]:
    """Return classification and whether combo-vs evidence conflicts."""
    conflict = any(rel.startswith("conflict:") for rel in combo_vs.values())
    known_block = False
    known_better = False
    for rel in combo_vs.values():
        parts = rel.split(":", 1)[-1].split("+") if rel.startswith("conflict:") else [rel]
        if "same" in parts or "worse" in parts:
            known_block = True
        if "better" in parts:
            known_better = True
    if known_block:
        return "no synergy", conflict
    if known_better:
        return "synergy", conflict
    return "undetermined", conflict


def rank_quadruple(
    context: tuple[str, str, str],
    pair: tuple[str, str],
    phenotype: str,
) -> QuadResult:
    members: dict[str, list] = {}
    for role in ROLES:
        key = (context, role_intervention(pair, role), phenotype)
        members[role] = list(entity_exps.get(key, []))

    id_to_role: dict[int, str] = {}
    for role, exps in members.items():
        for exp in exps:
            id_to_role[exp.id] = role

    better: set[tuple[str, str]] = set()
    same: set[frozenset[str]] = set()
    conflict_notes: list[str] = []
    higher_better = observed_higher_is_better(phenotype)

    # Comparative statements whose both ends sit in this quadruple.
    seen_pairs: set[frozenset[int]] = set()
    for role, exps in members.items():
        for exp in exps:
            if not isinstance(exp.outcome, ComparativeOutcome):
                continue
            other = by_id.get(exp.outcome.other_id)
            if other is None or other.id not in id_to_role:
                continue
            id_key = frozenset((exp.id, other.id))
            if id_key in seen_pairs:
                continue
            seen_pairs.add(id_key)
            this_role = id_to_role[exp.id]
            other_role = id_to_role[other.id]
            if this_role == other_role:
                continue
            rel = exp.outcome.relation
            if rel == "same":
                same.add(frozenset((this_role, other_role)))
                continue
            this_higher = rel == "higher"
            if this_higher == higher_better:
                add_better(better, this_role, other_role)
            else:
                add_better(better, other_role, this_role)

    # Absolute numeric comparison, only when both members have numbers.
    role_value: dict[str, float] = {}
    for role, exps in members.items():
        nums = [
            v
            for v in (numeric_outcome(exp.outcome) for exp in exps)
            if v is not None
        ]
        summary = unique_numeric(nums)
        if summary == "conflict":
            conflict_notes.append(f"{role} has conflicting absolute values {nums}")
        elif isinstance(summary, float):
            role_value[role] = summary
    for left, right in combinations(ROLES, 2):
        if left not in role_value or right not in role_value:
            continue
        lv, rv = role_value[left], role_value[right]
        if lv == rv:
            same.add(frozenset((left, right)))
        else:
            left_higher = lv > rv
            if left_higher == higher_better:
                add_better(better, left, right)
            else:
                add_better(better, right, left)

    close_relations(better, same)

    # Direct / closed conflicts on any pair, including non-combo pairs.
    for left, right in combinations(ROLES, 2):
        flags = []
        if (left, right) in better:
            flags.append(f"{left}>{right}")
        if (right, left) in better:
            flags.append(f"{right}>{left}")
        if frozenset((left, right)) in same:
            flags.append(f"{left}={right}")
        if len(flags) > 1:
            conflict_notes.append(f"{left} vs {right}: {', '.join(flags)}")

    combo_vs = {role: relation_of_combo(better, same, role) for role in OTHER_ROLES}
    classification, combo_conflict = classify_quad(combo_vs)
    conflict = combo_conflict or bool(conflict_notes)
    return QuadResult(
        context=context,
        pair=pair,
        phenotype=phenotype,
        member_ids={role: sorted(exp.id for exp in members[role]) for role in ROLES},
        combo_vs=combo_vs,
        classification=classification,
        conflict=conflict,
        conflict_notes=conflict_notes,
    )


results = [
    rank_quadruple(ctx, pair, pheno) for ctx, pair, pheno in sorted(quad_keys)
]


# %% [markdown]
# ## Report

# %%
class_counts = Counter(r.classification for r in results)
print("\nclassification counts:")
for label in ("synergy", "no synergy", "undetermined"):
    print(f"  {label}: {class_counts[label]}")

print("\nclassification by phenotype:")
for pheno in PHENOTYPE_BASES:
    sub = [r for r in results if r.phenotype == pheno]
    counts = Counter(r.classification for r in sub)
    print(
        f"  {pheno}: n={len(sub)}  "
        f"synergy={counts['synergy']}  "
        f"no synergy={counts['no synergy']}  "
        f"undetermined={counts['undetermined']}"
    )

n_complete = sum(1 for r in results if all(r.present.values()))
print(f"\ncomplete quadruples (all four members present): {n_complete} / {len(results)}")
print(f"quadruples with conflict flags: {sum(1 for r in results if r.conflict)}")

print("\nunique drug pairs:")
for pair in pairs_studied:
    print(f"  {pair[0]} + {pair[1]}")

synergy_pairs = sorted({r.pair for r in results if r.classification == "synergy"})
print(f"\nunique pairs with synergy in at least one quadruple: {len(synergy_pairs)}")
for pair in synergy_pairs:
    print(f"  {pair[0]} + {pair[1]}")

# Collapse apoptosis / proliferation calls for each (context, pair).
by_pair_ctx: dict[tuple, dict[str, QuadResult]] = defaultdict(dict)
for r in results:
    by_pair_ctx[(r.context, r.pair)][r.phenotype] = r


def phenotype_classification(
    phenos: dict[str, QuadResult],
    phenotype: str,
) -> str:
    """Return the studied call, or undetermined if that phenotype is unstudied."""
    item = phenos.get(phenotype)
    if item is None:
        return "undetermined"
    return item.classification


def phenotype_bits(phenos: dict[str, QuadResult]) -> str:
    return ", ".join(
        f"{pheno}={phenotype_classification(phenos, pheno)}"
        for pheno in PHENOTYPE_BASES
    )


def pair_context_category(phenos: dict[str, QuadResult]) -> str:
    labels = {
        phenotype_classification(phenos, pheno) for pheno in PHENOTYPE_BASES
    }
    if "synergy" in labels:
        return "synergy"
    if labels == {"undetermined"}:
        return "unknown"
    return "rest"


def fmt_pair_context(ctx: tuple[str, str, str], pair: tuple[str, str]) -> str:
    culture, notes, cell = ctx
    return (
        f"{cell}, {culture}, {notes or '-'}, {pair[0]}+{pair[1]}"
    )


categorized: dict[str, list[tuple]] = {
    "synergy": [],
    "unknown": [],
    "rest": [],
}
for (ctx, pair), phenos in sorted(
    by_pair_ctx.items(),
    key=lambda item: (
        item[0][0][2],
        item[0][0][0],
        item[0][0][1],
        item[0][1],
    ),
):
    categorized[pair_context_category(phenos)].append((ctx, pair, phenos))

print("\n(cell_line, culture, culture_notes, pair) categories:")
print(
    f"  1. synergy in at least one of apoptosis or proliferation: "
    f"{len(categorized['synergy'])}"
)
for ctx, pair, phenos in categorized["synergy"]:
    print(f"    {fmt_pair_context(ctx, pair)}  ({phenotype_bits(phenos)})")

print(f"  2. unknown in both: {len(categorized['unknown'])}")
if not categorized["unknown"]:
    print("    none")
else:
    for ctx, pair, phenos in categorized["unknown"]:
        print(f"    {fmt_pair_context(ctx, pair)}  ({phenotype_bits(phenos)})")

print(
    f"  3. rest (both no synergy, or no synergy + unknown): "
    f"{len(categorized['rest'])}"
)
if not categorized["rest"]:
    print("    none")
else:
    for ctx, pair, phenos in categorized["rest"]:
        print(f"    {fmt_pair_context(ctx, pair)}  ({phenotype_bits(phenos)})")

print(
    "\nper-quadruple table "
    "(A/B are the alphabetically first/second drug in pair):"
)
rows = []
for r in results:
    a, b = r.pair
    rows.append(
        {
            "cell_line": r.context[2],
            "culture": r.context[0],
            "culture_notes": r.context[1] or "-",
            "pair": f"{a}+{b}",
            "phenotype": r.phenotype,
            "none": "yes" if r.present["none"] else "no",
            "A": "yes" if r.present["A"] else "no",
            "B": "yes" if r.present["B"] else "no",
            "AB": "yes" if r.present["AB"] else "no",
            "vs_none": r.combo_vs["none"],
            "vs_A": r.combo_vs["A"],
            "vs_B": r.combo_vs["B"],
            "class": r.classification,
            "conflict": "yes" if r.conflict else "no",
        }
    )
table = pd.DataFrame(rows)
print(table.to_string(index=False))

print("\nconflict details:")
conflicted = [r for r in results if r.conflict]
if not conflicted:
    print("  none")
else:
    for r in conflicted:
        a, b = r.pair
        print(
            f"  {fmt_context(r.context)}  {a}+{b}  {r.phenotype}  "
            f"class={r.classification}"
        )
        for note in r.conflict_notes:
            print(f"    {note}")
        for role, rel in r.combo_vs.items():
            if rel.startswith("conflict:"):
                print(f"    combo vs {role}: {rel}")

# Phenotype conflict: same (context, pair) with apoptosis vs proliferation.
syn_vs_nosyn = []
syn_vs_undet = []
for (ctx, pair), phenos in sorted(by_pair_ctx.items()):
    apop = phenotype_classification(phenos, "Apoptosis")
    prol = phenotype_classification(phenos, "Proliferation")
    labels = {apop, prol}
    rec = (ctx, pair, apop, prol)
    if labels == {"synergy", "no synergy"}:
        syn_vs_nosyn.append(rec)
    elif "synergy" in labels and "undetermined" in labels:
        syn_vs_undet.append(rec)

print(
    "\napoptosis vs proliferation conflict "
    "(one synergy, the other no synergy): "
    f"{len(syn_vs_nosyn)}"
)
if not syn_vs_nosyn:
    print("  none")
else:
    for ctx, pair, apop, prol in syn_vs_nosyn:
        print(
            f"  {fmt_context(ctx)}  {pair[0]}+{pair[1]}  "
            f"Apoptosis={apop}  Proliferation={prol}"
        )

print(
    "\napoptosis vs proliferation mixed synergy/undetermined: "
    f"{len(syn_vs_undet)}"
)
if not syn_vs_undet:
    print("  none")
else:
    for ctx, pair, apop, prol in syn_vs_undet:
        print(
            f"  {fmt_context(ctx)}  {pair[0]}+{pair[1]}  "
            f"Apoptosis={apop}  Proliferation={prol}"
        )

print(f"\nwrote log: {LOG_PATH}")
sys.stdout = sys.__stdout__
_log_file.close()
