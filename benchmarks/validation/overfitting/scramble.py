#!/usr/bin/env python3
"""Seeded overfitting scramble for the breast-cancer base model and NAV data."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import pickle
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from boolmore.evaluation.constraint import check_model_constraints
from boolmore.io.bnet_primes import bnet_text_to_primes
from boolmore.io.load import load_json_config, load_model
from boolmore.io.paths import project_root
from boolmore.model import Model

HERE = Path(__file__).resolve().parent
ROOT = project_root()
DEFAULT_BASE = ROOT / "case_study" / "breast_cancer" / "parsimonious.bnet"
DEFAULT_CONFIG = ROOT / "case_study" / "breast_cancer" / "config.json"
DEFAULT_DATA = ROOT / "case_study" / "breast_cancer" / "data.csv"
DEFAULT_SEED = 1
SWAP_MULTIPLIER = 10
ATTEMPT_MULTIPLIER = 200

_ENTITY_RE = re.compile(r"^(.*)_(\d+)$")
_COMPARATIVE_THAN_RE = re.compile(r"^(higher|lower) than (\d+)$")
_COMPARATIVE_SAME_RE = re.compile(r"^same as (\d+)$")


@dataclass(frozen=True)
class Edge:
    """Directed signed edge, optionally labeled with a config constraint."""

    regulator: str
    target: str
    sign: str
    constraint: str = "none"

    @property
    def pair(self) -> tuple[str, str]:
        return (self.regulator, self.target)

    @property
    def is_self_loop(self) -> bool:
        return self.regulator == self.target

    @property
    def is_same_entity(self) -> bool:
        return same_entity(self.regulator, self.target)

    @property
    def frozen(self) -> bool:
        return self.is_self_loop or self.is_same_entity


def same_entity(left: str, right: str) -> bool:
    """Return True when two node names are levels of the same entity."""
    return entity_name(left) == entity_name(right) and left != right


def entity_name(node: str) -> str:
    """Strip a trailing ``_<digits>`` level suffix, matching BoolMORE entities."""
    match = _ENTITY_RE.fullmatch(node)
    return match.group(1) if match else node


def constraint_label(constraints: dict, regulator: str, target: str) -> str:
    """Return ``necessary``, ``regulate``, or ``none`` for one edge."""
    necessary = constraints.get("necessary") or {}
    regulate = constraints.get("regulate") or {}
    if regulator in necessary.get(target, []):
        return "necessary"
    if regulator in regulate.get(target, []):
        return "regulate"
    return "none"


def edges_from_model(model: Model, constraints: dict) -> list[Edge]:
    """Build the signed, constraint-labeled edge list from a base model."""
    edges: list[Edge] = []
    for target, regulators in model.regulators_dict.items():
        signs = model.signs_dict[target]
        for regulator, sign in zip(regulators, signs, strict=True):
            edges.append(
                Edge(
                    regulator=regulator,
                    target=target,
                    sign=sign,
                    constraint=constraint_label(constraints, regulator, target),
                )
            )
    edges.sort(key=lambda edge: (edge.regulator, edge.target, edge.sign))
    return edges


def node_order_from_bnet(path: Path) -> list[str]:
    """Return node names in the order they appear in a ``.bnet`` file."""
    names: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        compact = "".join(line.lower().split())
        if compact.startswith("targets,factors"):
            continue
        if "," not in line:
            continue
        names.append(line.split(",", 1)[0].strip())
    return names


def constant_values(model: Model) -> dict[str, str]:
    """Map constant nodes to their Boolean value ``0`` or ``1``."""
    constants: dict[str, str] = {}
    for node, regulators in model.regulators_dict.items():
        if regulators:
            continue
        rr = model.rr_dict[node]
        if rr not in {"0", "1"}:
            raise ValueError(f"Node {node} has no regulators but is not constant")
        constants[node] = rr
    return constants


def swappable_edges(edges: Sequence[Edge]) -> list[Edge]:
    """Return edges that may be selected for cross-wiring."""
    return [edge for edge in edges if not edge.frozen]


def endpoints_distinct(left: Edge, right: Edge) -> bool:
    """True when the two edges use four distinct nodes."""
    return len({left.regulator, left.target, right.regulator, right.target}) == 4


def pair_index(edges: Iterable[Edge]) -> set[tuple[str, str]]:
    """Return the set of regulator-target pairs currently present."""
    return {edge.pair for edge in edges}


def try_cross_wire(
    edges: list[Edge],
    left_index: int,
    right_index: int,
    occupied: set[tuple[str, str]],
) -> tuple[Edge, Edge] | None:
    """Cross-wire two edges if the swap is legal.

    Sign and constraint stay with the original regulator. Returns the two
    rewired edges, or ``None`` when the pair must be rejected.
    """
    left = edges[left_index]
    right = edges[right_index]
    if left.frozen or right.frozen:
        return None
    if not endpoints_distinct(left, right):
        return None

    new_left = replace(left, target=right.target)
    new_right = replace(right, target=left.target)
    if new_left.is_same_entity or new_right.is_same_entity:
        return None
    if new_left.pair in occupied or new_right.pair in occupied:
        return None
    return new_left, new_right


def scramble_edges(
    edges: Sequence[Edge],
    rng: random.Random,
    n_swaps: int,
    *,
    max_attempts: int | None = None,
) -> tuple[list[Edge], dict[str, int]]:
    """Apply ``n_swaps`` successful degree-preserving cross-wires."""
    current = list(edges)
    occupied = pair_index(current)
    swappable_idx = [i for i, edge in enumerate(current) if not edge.frozen]
    if n_swaps < 0:
        raise ValueError(f"n_swaps must be >= 0, got {n_swaps}")
    if n_swaps and len(swappable_idx) < 2:
        raise ValueError("Need at least two swappable edges to scramble the graph")

    if max_attempts is None:
        max_attempts = max(10_000, ATTEMPT_MULTIPLIER * max(n_swaps, 1))

    successes = 0
    attempts = 0
    while successes < n_swaps:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Failed to complete {n_swaps} swaps after {max_attempts} attempts "
                f"({successes} succeeded)"
            )
        left_index, right_index = rng.sample(swappable_idx, 2)
        swapped = try_cross_wire(current, left_index, right_index, occupied)
        if swapped is None:
            continue
        new_left, new_right = swapped
        occupied.remove(current[left_index].pair)
        occupied.remove(current[right_index].pair)
        occupied.add(new_left.pair)
        occupied.add(new_right.pair)
        current[left_index] = new_left
        current[right_index] = new_right
        successes += 1

    current.sort(key=lambda edge: (edge.regulator, edge.target, edge.sign))
    return current, {"n_swaps": successes, "n_attempts": attempts}


def constraints_from_edges(edges: Sequence[Edge], template: dict) -> dict:
    """Rebuild regulate/necessary maps from scrambled edge labels."""
    regulate: dict[str, list[str]] = defaultdict(list)
    necessary: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.constraint == "regulate":
            regulate[edge.target].append(edge.regulator)
        elif edge.constraint == "necessary":
            necessary[edge.target].append(edge.regulator)

    constraints = copy.deepcopy(template)
    constraints["regulate"] = {
        target: sorted(regs) for target, regs in sorted(regulate.items())
    }
    constraints["necessary"] = {
        target: sorted(regs) for target, regs in sorted(necessary.items())
    }
    constraints.setdefault("fixed", [])
    constraints.setdefault("group", {})
    constraints.setdefault("possible_constant", [])
    return constraints


def signed_and_rule(regulators: Sequence[tuple[str, str]]) -> str:
    """Return a signed AND BoolNet expression for ``(regulator, sign)`` pairs."""
    if not regulators:
        raise ValueError("signed AND requires at least one regulator")
    literals = [
        regulator if sign == "1" else f"!{regulator}"
        for regulator, sign in regulators
    ]
    return " & ".join(literals)


def rebuild_bnet(
    edges: Sequence[Edge],
    *,
    node_order: Sequence[str],
    constants: dict[str, str],
) -> str:
    """Rebuild parsimonious-style rules from the scrambled edge list."""
    incoming: dict[str, list[tuple[str, str]]] = {node: [] for node in node_order}
    for edge in edges:
        incoming.setdefault(edge.target, []).append((edge.regulator, edge.sign))

    lines: list[str] = []
    for node in node_order:
        regulators = sorted(incoming.get(node, []), key=lambda item: item[0])
        if node in constants:
            if regulators:
                raise ValueError(f"Constant node {node} gained regulators")
            lines.append(f"{node},\t{constants[node]}")
            continue
        if not regulators:
            raise ValueError(f"Non-constant node {node} lost all regulators")
        if regulators == [(node, "1")]:
            lines.append(f"{node},\t{node}")
            continue
        lines.append(f"{node},\t{signed_and_rule(regulators)}")
    return "\n".join(lines) + "\n"


def model_from_bnet_text(text: str) -> Model:
    """Load a Model from BoolNet text."""
    return Model.from_primes(bnet_text_to_primes(text))


def write_model(model: Model, stem: Path, header: str) -> None:
    """Write ``.bnet`` and ``.pkl`` files for a scrambled model."""
    bnet_path = stem.with_suffix(".bnet")
    pkl_path = stem.with_suffix(".pkl")
    with bnet_path.open("w", encoding="utf-8") as handle:
        handle.write(header.rstrip() + "\n")
        handle.write("targets,\tfactors\n")
        handle.write(model.bnet)
        if not model.bnet.endswith("\n"):
            handle.write("\n")
    with pkl_path.open("wb") as handle:
        pickle.dump(model.primes, handle)


def degree_maps(edges: Sequence[Edge]) -> tuple[Counter[str], Counter[str]]:
    """Return in-degree and out-degree counters."""
    indegree: Counter[str] = Counter()
    outdegree: Counter[str] = Counter()
    for edge in edges:
        outdegree[edge.regulator] += 1
        indegree[edge.target] += 1
    return indegree, outdegree


def assert_graph_invariants(original: Sequence[Edge], scrambled: Sequence[Edge]) -> None:
    """Raise if scramble changed degrees, signs, constraints, or frozen edges."""
    if len(original) != len(scrambled):
        raise AssertionError("Edge count changed during scramble")

    orig_in, orig_out = degree_maps(original)
    new_in, new_out = degree_maps(scrambled)
    if orig_in != new_in or orig_out != new_out:
        raise AssertionError("In/out degrees changed during scramble")

    if Counter(edge.sign for edge in original) != Counter(edge.sign for edge in scrambled):
        raise AssertionError("Sign inventory changed during scramble")
    if Counter(edge.constraint for edge in original) != Counter(
        edge.constraint for edge in scrambled
    ):
        raise AssertionError("Constraint inventory changed during scramble")
    if Counter((edge.sign, edge.constraint) for edge in original) != Counter(
        (edge.sign, edge.constraint) for edge in scrambled
    ):
        raise AssertionError("Sign/constraint pairing inventory changed")

    frozen_orig = sorted(
        (edge.regulator, edge.target, edge.sign, edge.constraint)
        for edge in original
        if edge.frozen
    )
    frozen_new = sorted(
        (edge.regulator, edge.target, edge.sign, edge.constraint)
        for edge in scrambled
        if edge.frozen
    )
    if frozen_orig != frozen_new:
        raise AssertionError("Frozen self-loop or same-entity edges were changed")

    pairs = [edge.pair for edge in scrambled]
    if len(pairs) != len(set(pairs)):
        raise AssertionError("Scrambled graph has duplicate regulator-target pairs")


def is_comparative(value: str) -> bool:
    """Return True if a NAV Value cell is a comparative statement."""
    text = value.strip()
    return bool(
        _COMPARATIVE_THAN_RE.fullmatch(text) or _COMPARATIVE_SAME_RE.fullmatch(text)
    )


def parse_comparative(value: str) -> tuple[str, str]:
    """Parse a comparative Value into ``(relation, other_id)``."""
    text = value.strip()
    than = _COMPARATIVE_THAN_RE.fullmatch(text)
    if than is not None:
        return than.group(1), than.group(2)
    same = _COMPARATIVE_SAME_RE.fullmatch(text)
    if same is not None:
        return "same", same.group(1)
    raise ValueError(f"Not a comparative outcome: {value!r}")


def flip_absolute(value: str) -> str:
    """Flip an absolute observation: ``0↔1`` and ``x → 1-x``."""
    text = value.strip()
    number = float(text)
    flipped = 1.0 - number
    if text in {"0", "1"}:
        return str(int(flipped))
    return format(flipped, ".10g")


def comparative_pairs(rows: Sequence[dict[str, str]]) -> list[tuple[str, str, str]]:
    """Return unique comparative pairs as ``(id_a, id_b, relation_of_a)``.

    ``id_a`` is the smaller numeric id. ``relation_of_a`` is ``higher``,
    ``lower``, or ``same``.
    """
    by_id = {row["id"]: row for row in rows}
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[str, str, str]] = []
    for row in rows:
        value = row["Value"]
        if not is_comparative(value):
            continue
        relation, other_id = parse_comparative(value)
        left, right = sorted((row["id"], other_id), key=lambda item: int(item))
        key = (left, right)
        if key in seen:
            continue
        seen.add(key)
        if left == row["id"]:
            relation_left = relation
        else:
            partner = by_id[left]
            relation_left, _ = parse_comparative(partner["Value"])
        pairs.append((left, right, relation_left))
    pairs.sort(key=lambda item: (int(item[0]), int(item[1])))
    return pairs


TRAIN_FRACTION = 0.8


def split_train_valid_rows(
    rows: Sequence[dict[str, str]],
    rng: random.Random,
    *,
    train_fraction: float = TRAIN_FRACTION,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, int | float]]:
    """Split NAV rows into train/validation, keeping comparative partners together.

    Train membership is filled first with about ``train_fraction`` of the
    comparative pairs, then with absolute observations until the train set
    reaches about ``train_fraction`` of all rows.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")

    pairs = comparative_pairs(rows)
    absolutes = [row for row in rows if not is_comparative(row["Value"])]
    n_train_pairs = int(round(train_fraction * len(pairs)))
    n_train_total = int(round(train_fraction * len(rows)))
    n_train_abs = n_train_total - 2 * n_train_pairs
    if n_train_pairs > len(pairs):
        raise ValueError("Requested more train pairs than available")
    if n_train_abs < 0:
        raise ValueError(
            "Comparative train rows already exceed the train-size target"
        )
    if n_train_abs > len(absolutes):
        raise ValueError(
            "Not enough absolute observations to fill the train split"
        )

    train_pairs = rng.sample(pairs, n_train_pairs) if n_train_pairs else []
    train_abs = rng.sample(absolutes, n_train_abs) if n_train_abs else []
    train_ids = {row["id"] for row in train_abs}
    for left_id, right_id, _relation in train_pairs:
        train_ids.add(left_id)
        train_ids.add(right_id)

    train_rows = [dict(row) for row in rows if row["id"] in train_ids]
    valid_rows = [dict(row) for row in rows if row["id"] not in train_ids]
    stats: dict[str, int | float] = {
        "train_fraction": train_fraction,
        "n_rows": len(rows),
        "n_pairs": len(pairs),
        "n_absolute": len(absolutes),
        "n_train_pairs": n_train_pairs,
        "n_train_absolute": n_train_abs,
        "n_train_rows": len(train_rows),
        "n_valid_rows": len(valid_rows),
        "n_valid_pairs": len(pairs) - n_train_pairs,
        "n_valid_absolute": len(absolutes) - n_train_abs,
    }
    return train_rows, valid_rows, stats


def scramble_data_rows(
    rows: Sequence[dict[str, str]],
    rng: random.Random,
) -> tuple[list[dict[str, str]], dict[str, float | int]]:
    """Scramble absolute values and comparative relations in copied NAV rows."""
    scrambled = [dict(row) for row in rows]
    by_id = {row["id"]: row for row in scrambled}

    n_absolute = 0
    n_flips = 0
    for row in scrambled:
        if is_comparative(row["Value"]):
            continue
        n_absolute += 1
        if rng.random() < 0.5:
            row["Value"] = flip_absolute(row["Value"])
            n_flips += 1

    pairs = comparative_pairs(rows)
    n_pairs = len(pairs)
    n_hl = sum(1 for _, _, relation in pairs if relation != "same")
    n_same = n_pairs - n_hl
    hl_ratio = (n_hl / n_pairs) if n_pairs else 0.0

    assigned_hl = 0
    assigned_same = 0
    for left_id, right_id, _original in pairs:
        if n_pairs and rng.random() < hl_ratio:
            assigned_hl += 1
            left_is_higher = rng.random() < 0.5
            if left_is_higher:
                by_id[left_id]["Value"] = f"higher than {right_id}"
                by_id[right_id]["Value"] = f"lower than {left_id}"
            else:
                by_id[left_id]["Value"] = f"lower than {right_id}"
                by_id[right_id]["Value"] = f"higher than {left_id}"
        else:
            assigned_same += 1
            by_id[left_id]["Value"] = f"same as {right_id}"
            by_id[right_id]["Value"] = f"same as {left_id}"

    stats: dict[str, float | int] = {
        "n_absolute": n_absolute,
        "n_absolute_flips": n_flips,
        "n_comparative_pairs": n_pairs,
        "n_comparative_hl_pairs": n_hl,
        "n_comparative_same_pairs": n_same,
        "comparative_hl_ratio": hl_ratio,
        "n_assigned_hl_pairs": assigned_hl,
        "n_assigned_same_pairs": assigned_same,
    }
    return scrambled, stats


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV into field names and row dictionaries."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def write_csv_rows(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, str]],
) -> None:
    """Write NAV rows back to CSV, preserving column order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def relative_to_root(path: Path) -> str:
    """Return a project-root-relative POSIX path for config files."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def scramble_model(
    *,
    seed: int,
    base_path: Path = DEFAULT_BASE,
    config_path: Path = DEFAULT_CONFIG,
    n_swaps: int | None = None,
) -> tuple[Model, dict, dict, list[Edge]]:
    """Scramble the base graph and rebuild a constraint-satisfying model."""
    config = load_json_config(config_path)
    constraints = config["constraints"]
    model = load_model(base_path)
    original_edges = edges_from_model(model, constraints)
    n_swappable = len(swappable_edges(original_edges))
    if n_swaps is None:
        n_swaps = SWAP_MULTIPLIER * n_swappable

    model_rng = random.Random(seed)
    scrambled_edges, swap_stats = scramble_edges(original_edges, model_rng, n_swaps)
    assert_graph_invariants(original_edges, scrambled_edges)

    node_order = node_order_from_bnet(base_path)
    constants = constant_values(model)
    bnet_text = rebuild_bnet(
        scrambled_edges, node_order=node_order, constants=constants
    )
    scrambled_model = model_from_bnet_text(bnet_text)
    scrambled_constraints = constraints_from_edges(scrambled_edges, constraints)
    if not check_model_constraints(scrambled_model, scrambled_constraints):
        raise RuntimeError("Scrambled model does not satisfy scrambled constraints")

    swap_stats = {
        **swap_stats,
        "n_swappable_edges": n_swappable,
        "n_edges": len(original_edges),
        "n_self_loops": sum(1 for edge in original_edges if edge.is_self_loop),
        "n_same_entity_edges": sum(
            1
            for edge in original_edges
            if edge.is_same_entity and not edge.is_self_loop
        ),
    }
    return scrambled_model, scrambled_constraints, swap_stats, original_edges


def scramble_breast_cancer(
    *,
    seed: int = DEFAULT_SEED,
    n_swaps: int | None = None,
    base_path: Path = DEFAULT_BASE,
    config_path: Path = DEFAULT_CONFIG,
    data_path: Path = DEFAULT_DATA,
    output_dir: Path | None = None,
) -> dict:
    """Scramble the breast-cancer graph and data, then write artifacts."""
    config = load_json_config(config_path)
    scrambled_model, scrambled_constraints, swap_stats, _original = scramble_model(
        seed=seed,
        base_path=base_path,
        config_path=config_path,
        n_swaps=n_swaps,
    )

    fieldnames, rows = read_csv_rows(data_path)
    data_rng = random.Random(seed)
    scrambled_rows, data_stats = scramble_data_rows(rows, data_rng)

    if output_dir is None:
        output_dir = HERE / "artifacts" / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_stem = output_dir / "scrambled"
    write_model(
        scrambled_model,
        model_stem,
        header=(
            f"# scrambled breast-cancer base model seed={seed} "
            f"swaps={swap_stats['n_swaps']}"
        ),
    )

    data_out = output_dir / "scrambled_data.csv"
    write_csv_rows(data_out, fieldnames, scrambled_rows)

    scrambled_config = copy.deepcopy(config)
    scrambled_config["base"] = relative_to_root(model_stem.with_suffix(".pkl"))
    scrambled_config["start"] = scrambled_config["base"]
    scrambled_config["data"] = relative_to_root(data_out)
    scrambled_config["constraints"] = scrambled_constraints
    config_out = output_dir / "scrambled_config.json"
    config_out.write_text(
        json.dumps(scrambled_config, indent=4) + "\n", encoding="utf-8"
    )

    meta = {
        "seed": seed,
        **swap_stats,
        **data_stats,
        "base": relative_to_root(base_path),
        "config": relative_to_root(config_path),
        "data": relative_to_root(data_path),
        "output_dir": relative_to_root(output_dir),
    }
    meta_out = output_dir / "scramble_meta.json"
    meta_out.write_text(json.dumps(meta, indent=4) + "\n", encoding="utf-8")
    return meta


def build_parser() -> argparse.ArgumentParser:
    """CLI parser for the overfitting scramble."""
    parser = argparse.ArgumentParser(
        description=(
            "Write a seeded scrambled breast-cancer base model and NAV dataset "
            "for overfitting validation."
        )
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--swaps",
        type=int,
        default=None,
        help="Successful cross-wires (default: 10 * n_swappable_edges)",
    )
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Artifact directory (default: artifacts/seed_<seed>/)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the scramble CLI."""
    args = build_parser().parse_args(argv)
    meta = scramble_breast_cancer(
        seed=args.seed,
        n_swaps=args.swaps,
        base_path=args.base,
        config_path=args.config,
        data_path=args.data,
        output_dir=args.output_dir,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
