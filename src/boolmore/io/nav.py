"""Import NAV-style experiments from TSV or CSV files."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from boolmore.evaluation.agreement import (
    _related_node_names,
    check_co_located_outcomes,
    entity_max_level,
)
from boolmore.experiment import NAVExperiment
from boolmore.outcome import (
    ComparativeOutcome,
    format_outcome_range,
    parse_outcome,
    resolve_outcome_range,
)
from boolmore.types import Assignment

_DEFAULT_ID_COL: tuple[str, ...] = ("ID",)
_DEFAULT_WEIGHT_COL: tuple[str, ...] = ("Score", "Weight")
_DEFAULT_OBSERVED_COL: tuple[str, ...] = ("Observed node",)
_DEFAULT_OUTCOME_COL: tuple[str, ...] = ("Categorization", "Value")
_DEFAULT_PROVENANCE_COL: tuple[str, ...] = ("Provenance",)
_DEFAULT_FIXES_COLS: tuple[str, ...] = ("Source", "Perturbation", "Intervention")
_OUTCOME_RANGE_HEADER = "Outcome range"
_WEIGHT_MODES = frozenset({"imported", "provenance_triple"})
_NOTES_HEADER_NORM = "notes"
_COMPARATIVE_INVERSE: dict[str, str] = {
    "higher": "lower",
    "lower": "higher",
    "same": "same",
}


def _normalize_header(name: str) -> str:
    """Normalize a column name for matching."""
    text = name.strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def _is_notes_header(name: str) -> bool:
    """True when ``name`` is the Notes column (not e.g. Culture notes)."""
    return _normalize_header(name) == _NOTES_HEADER_NORM


def _row_metadata(
    headers: Sequence[str],
    row: Sequence[str],
    header_index: Mapping[str, int],
    consumed: Collection[str],
) -> dict[str, str]:
    """Collect non-consumed, non-Notes input cells as experiment metadata."""
    metadata: dict[str, str] = {}
    for header in headers:
        if header in consumed or _is_notes_header(header):
            continue
        idx = header_index[header]
        metadata[header] = row[idx].strip() if idx < len(row) else ""
    return metadata


def _as_alias_list(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [value]
    return list(value)


def _resolve_single_column(
    headers: list[str],
    aliases: str | Sequence[str],
    role: str,
) -> str:
    """Return the unique original header matching one of ``aliases``.

    Raises
    ------
    ValueError
        If zero or more than one header matches.
    """
    alias_norms = {_normalize_header(a) for a in _as_alias_list(aliases)}
    matches = [h for h in headers if _normalize_header(h) in alias_norms]
    if not matches:
        raise ValueError(
            f"No column found for '{role}'. "
            f"Looked for aliases {_as_alias_list(aliases)!r} among headers {headers!r}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous columns for '{role}': {matches!r} "
            f"(aliases {_as_alias_list(aliases)!r})"
        )
    return matches[0]


def _resolve_fixes_columns(
    headers: list[str],
    fixes_cols: Sequence[str],
) -> list[str]:
    """Return original headers that match ``fixes_cols``, skipping absent names.

    Raises
    ------
    ValueError
        If a listed name matches more than one header.
    """
    header_by_norm: dict[str, list[str]] = {}
    for h in headers:
        header_by_norm.setdefault(_normalize_header(h), []).append(h)

    resolved: list[str] = []
    seen: set[str] = set()
    for name in fixes_cols:
        norm = _normalize_header(name)
        candidates = header_by_norm.get(norm, [])
        if not candidates:
            continue
        if len(candidates) > 1:
            raise ValueError(
                f"Ambiguous columns for fixes name {name!r}: {candidates!r}"
            )
        header = candidates[0]
        if header not in seen:
            resolved.append(header)
            seen.add(header)
    return resolved


def _parse_fix_token(token: str) -> tuple[str, int]:
    """Parse one assignment token as ``Node=0|1`` or legacy ``Node KO|CA``."""
    token = token.strip()
    if not token:
        raise ValueError("Empty assignment token")

    if "=" in token:
        node, value_str = token.split("=", 1)
        node = node.strip()
        value_str = value_str.strip()
        if not node:
            raise ValueError(f"Empty node in assignment '{token}'")
        if value_str not in {"0", "1"}:
            raise ValueError(f"Invalid value '{value_str}' in assignment '{token}'")
        return node, int(value_str)

    parts = token.split()
    if len(parts) != 2:
        raise ValueError(
            f"Invalid assignment '{token}'. "
            "Expected 'Node=0|1' or legacy 'Node KO|CA'"
        )
    node, value_str = parts[0].strip(), parts[1].strip().upper()
    if not node:
        raise ValueError(f"Empty node in assignment '{token}'")
    if value_str == "KO":
        return node, 0
    if value_str == "CA":
        return node, 1
    raise ValueError(
        f"Invalid assignment '{token}'. "
        "Expected 'Node=0|1' or legacy 'Node KO|CA'"
    )


def _parse_fixes_cell(cell: str) -> list[tuple[str, int]]:
    """Parse a comma-separated fixes cell into ``(node, value)`` pairs.

    A blank cell, or a cell that is only ``-``, is treated as empty.
    """
    text = cell.strip() if cell else ""
    if not text or text == "-":
        return []
    items: list[tuple[str, int]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        items.append(_parse_fix_token(part))
    return items


def _merge_fixes(
    cells: Sequence[str],
    *,
    row_id: str | None = None,
    allow_override: bool = False,
) -> tuple[tuple[str, int], ...]:
    """Merge fixes cells into a unique ``(node, value)`` mapping.

    Parameters
    ----------
    allow_override :
        When ``False`` (default), any node that appears more than once raises.
        When ``True``, a later cell's assignment for the same node replaces an
        earlier one. Duplicate nodes within a single cell always raise.
    """
    seen: dict[str, int] = {}
    for cell in cells:
        cell_nodes: set[str] = set()
        for node, value in _parse_fixes_cell(cell):
            where = f" (row id={row_id})" if row_id is not None else ""
            if node in cell_nodes:
                raise ValueError(f"Duplicate node '{node}' in fixes{where}")
            cell_nodes.add(node)
            if node in seen and not allow_override:
                prev = seen[node]
                if prev != value:
                    raise ValueError(
                        f"Inconsistent fixes for node '{node}'{where}: "
                        f"{prev} vs {value}"
                    )
                raise ValueError(f"Duplicate node '{node}' in fixes{where}")
            seen[node] = value
    return tuple(sorted(seen.items(), key=lambda x: x[0]))


def _apply_observed_to_fixes(
    fixes: tuple[tuple[str, int], ...],
    observed: str,
    fixes_cells: Sequence[str],
    *,
    row_id: str | None = None,
    allow_override: bool = False,
) -> tuple[tuple[str, int], ...]:
    """Enforce observed-vs-fixes rules; optionally drop observed from fixes."""
    where = f" (row id={row_id})" if row_id is not None else ""
    fixed_nodes = {node for node, _ in fixes}
    if not allow_override:
        if observed in fixed_nodes:
            raise ValueError(
                f"Node '{observed}' appears in both fixes and observed{where}"
            )
        return fixes

    if fixes_cells:
        last_nodes = {node for node, _ in _parse_fixes_cell(fixes_cells[-1])}
        if observed in last_nodes:
            raise ValueError(
                f"Node '{observed}' appears in both the last fixes column "
                f"and observed{where}"
            )
    if observed not in fixed_nodes:
        return fixes
    return tuple((node, value) for node, value in fixes if node != observed)


def _apply_observed_to_context_intervention(
    context: Assignment,
    intervention: Assignment,
    observed: str,
    *,
    row_id: str | None = None,
) -> tuple[Assignment, Assignment]:
    """Drop observed from context; forbid observed in intervention."""
    where = f" (row id={row_id})" if row_id is not None else ""
    if any(node == observed for node, _ in intervention):
        raise ValueError(
            f"Node '{observed}' appears in both intervention and observed{where}"
        )
    if any(node == observed for node, _ in context):
        context = tuple((node, value) for node, value in context if node != observed)
    return context, intervention


def _reformat_fixes_cell(cell: str) -> str:
    """Rewrite a fixes cell to standard ``name=value`` tokens.

    A cell that is only ``-`` is rewritten as empty.
    """
    if not cell or not cell.strip():
        return cell
    if cell.strip() == "-":
        return ""
    tokens: list[str] = []
    for part in cell.split(","):
        part = part.strip()
        if not part:
            continue
        node, value = _parse_fix_token(part)
        tokens.append(f"{node}={value}")
    return ",".join(tokens)


def _fixes_cell_needs_rewrite(cell: str) -> bool:
    """Return True when a fixes cell is not already in canonical form."""
    return _reformat_fixes_cell(cell) != cell


def _outcome_range_header_index(headers: Sequence[str]) -> int | None:
    """Return the index of an existing Outcome range column, if any."""
    target = _normalize_header(_OUTCOME_RANGE_HEADER)
    for i, header in enumerate(headers):
        if _normalize_header(header) == target:
            return i
    return None


def _delimiter_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".tsv":
        return "\t"
    if suffix == ".csv":
        return ","
    raise ValueError(f"Unsupported NAV data format: {path} (expected .tsv or .csv)")


def _valid_lines(file):
    for line in file:
        if line.startswith("#") or line.isspace():
            continue
        yield line


def _format_weight(weight: float) -> str:
    """Format a weight for CSV without unnecessary trailing zeros."""
    return format(weight, ".12g")


def _with_weight(exp: NAVExperiment, weight: float) -> NAVExperiment:
    """Return a copy of ``exp`` with a replaced weight."""
    return NAVExperiment(
        id=exp.id,
        observed=exp.observed,
        outcome=exp.outcome,
        context=exp.context,
        intervention=exp.intervention,
        weight=weight,
        metadata=exp.metadata,
    )


def _recalculate_weights_by_provenance_triples(
    exps: list[NAVExperiment],
    provenances: list[str],
) -> list[float]:
    """Assign weights from unique (context, intervention, observed) triples.

    For each provenance group, the weight budget equals the number of unique
    triples. Absolute statements each get weight ``1``; comparative statements
    share the remainder evenly.
    """
    if len(exps) != len(provenances):
        raise ValueError(
            "experiment and provenance lists differ in length "
            f"({len(exps)} vs {len(provenances)})"
        )

    groups: dict[str, list[int]] = defaultdict(list)
    for index, provenance in enumerate(provenances):
        groups[provenance].append(index)

    weights = [0.0] * len(exps)
    for provenance, indices in groups.items():
        triples = {
            (exps[i].context, exps[i].intervention, exps[i].observed)
            for i in indices
        }
        n_triples = len(triples)
        absolute_indices = [
            i for i in indices if not isinstance(exps[i].outcome, ComparativeOutcome)
        ]
        comparative_indices = [
            i for i in indices if isinstance(exps[i].outcome, ComparativeOutcome)
        ]
        remaining = n_triples - len(absolute_indices)
        if remaining < 0:
            raise ValueError(
                f"Provenance {provenance!r} has {len(absolute_indices)} absolute "
                f"statements but only {n_triples} unique "
                f"(context, intervention, observed) triples"
            )
        for i in absolute_indices:
            weights[i] = 1.0
        if comparative_indices:
            share = remaining / len(comparative_indices)
            for i in comparative_indices:
                weights[i] = share
    return weights


def reweight_by_provenance_triples(
    experiments: Sequence[NAVExperiment],
    provenances: Sequence[str],
) -> list[NAVExperiment]:
    """Return copies of ``experiments`` with provenance-triple weights.

    Same semantics as ``import_NAV_exps(..., weight_mode="provenance_triple")``,
    applied to an arbitrary experiment list. ``provenances`` must align 1:1
    with ``experiments``.
    """
    exps = list(experiments)
    weights = _recalculate_weights_by_provenance_triples(exps, list(provenances))
    return [_with_weight(exp, weight) for exp, weight in zip(exps, weights, strict=True)]


def _iter_csv_id_rows(
    path: Path,
    *,
    id_col: str | Sequence[str],
    extra_roles: Mapping[str, str | Sequence[str]],
) -> Iterable[tuple[int, dict[str, str]]]:
    """Yield ``(id, {role: cell})`` for each data row of a NAV CSV/TSV."""
    delimiter = _delimiter_for_path(path)
    with path.open("r", newline="") as file:
        reader = csv.reader(_valid_lines(file), delimiter=delimiter)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Empty NAV data file: {path}") from exc
        headers = [h.strip() for h in headers]
        id_header = _resolve_single_column(headers, id_col, "id")
        role_headers = {
            role: _resolve_single_column(headers, aliases, role)
            for role, aliases in extra_roles.items()
        }
        header_index = {name: i for i, name in enumerate(headers)}
        for row in reader:
            if len(row) < len(headers):
                row = row + [""] * (len(headers) - len(row))

            def cell(name: str) -> str:
                return row[header_index[name]].strip()

            exp_id = int(cell(id_header))
            values = {role: cell(header) for role, header in role_headers.items()}
            yield exp_id, values


def experiment_ids_where(
    location: str | Path,
    column: str,
    value: str,
    *,
    id_col: str | Sequence[str] = _DEFAULT_ID_COL,
) -> list[int]:
    """Return experiment ids whose ``column`` cell equals ``value``."""
    path = Path(location)
    return [
        exp_id
        for exp_id, cells in _iter_csv_id_rows(
            path, id_col=id_col, extra_roles={"column": column}
        )
        if cells["column"] == value
    ]


def experiment_ids_by_column(
    location: str | Path,
    column: str,
    *,
    id_col: str | Sequence[str] = _DEFAULT_ID_COL,
) -> dict[str, list[int]]:
    """Group experiment ids by the distinct values of ``column``."""
    path = Path(location)
    grouped: dict[str, list[int]] = defaultdict(list)
    for exp_id, cells in _iter_csv_id_rows(
        path, id_col=id_col, extra_roles={"column": column}
    ):
        grouped[cells["column"]].append(exp_id)
    return dict(grouped)


def experiment_group_by_id(
    location: str | Path,
    column: str,
    *,
    id_col: str | Sequence[str] = _DEFAULT_ID_COL,
) -> dict[int, str]:
    """Return a mapping from experiment id to the value of ``column``."""
    path = Path(location)
    return {
        exp_id: cells["column"]
        for exp_id, cells in _iter_csv_id_rows(
            path, id_col=id_col, extra_roles={"column": column}
        )
    }


def experiment_provenance_by_id(
    location: str | Path,
    *,
    id_col: str | Sequence[str] = _DEFAULT_ID_COL,
    provenance_col: str | Sequence[str] = _DEFAULT_PROVENANCE_COL,
) -> dict[int, str]:
    """Return a mapping from experiment id to provenance label."""
    path = Path(location)
    return {
        exp_id: cells["provenance"]
        for exp_id, cells in _iter_csv_id_rows(
            path, id_col=id_col, extra_roles={"provenance": provenance_col}
        )
    }


def cross_group_comparative_ids(
    experiments: Sequence[NAVExperiment],
    id_to_group: Mapping[int, str],
) -> set[int]:
    """Return ids of comparative experiments that compare across groups.

    Both sides of a cross-group comparative pair are included when both ids
    appear in ``id_to_group`` with different labels.
    """
    cross: set[int] = set()
    for exp in experiments:
        if not isinstance(exp.outcome, ComparativeOutcome):
            continue
        group = id_to_group.get(exp.id)
        other_group = id_to_group.get(exp.outcome.other_id)
        if group is None or other_group is None:
            continue
        if group != other_group:
            cross.add(exp.id)
            cross.add(exp.outcome.other_id)
    return cross


def ids_with_partners_in_subset(
    experiments: Sequence[NAVExperiment],
    keep_ids: Collection[int],
) -> list[int]:
    """Return ids from ``keep_ids`` whose comparative partners are also kept.

    Walks ``experiments`` in order. Absolute experiments in ``keep_ids`` are
    always kept. A comparative experiment is kept only when its ``other_id``
    is also in ``keep_ids``. Ids in ``keep_ids`` that are absent from
    ``experiments`` are ignored.
    """
    keep = set(keep_ids)
    kept: list[int] = []
    for exp in experiments:
        if exp.id not in keep:
            continue
        if isinstance(exp.outcome, ComparativeOutcome):
            if exp.outcome.other_id not in keep:
                continue
        kept.append(exp.id)
    return kept


def import_NAV_exps(
    location: str | Path,
    *,
    id_col: str | Sequence[str] = _DEFAULT_ID_COL,
    weight_col: str | Sequence[str] = _DEFAULT_WEIGHT_COL,
    observed_col: str | Sequence[str] = _DEFAULT_OBSERVED_COL,
    outcome_col: str | Sequence[str] = _DEFAULT_OUTCOME_COL,
    provenance_col: str | Sequence[str] | None = None,
    fixes_cols: Sequence[str] | None = None,
    context_cols: Sequence[str] | None = None,
    intervention_cols: Sequence[str] | None = None,
    fixes_allow_override: bool | None = None,
    node_names: Sequence[str] | None = None,
    weight_mode: Literal["imported", "provenance_triple"] = "imported",
    write_preprocessed: bool = False,
) -> list[NAVExperiment]:
    """Import NAV experiments from a ``.tsv`` or ``.csv`` file.

    Columns are resolved by normalized header name (case-insensitive; spaces and
    hyphens become underscores), not by position.

    Parameters
    ----------
    location : str or Path
        Path to a ``.tsv`` or ``.csv`` file.
    id_col, weight_col, observed_col, outcome_col :
        Alias or aliases for each required single-column role. Exactly one
        header must match.
    provenance_col :
        Alias or aliases for the provenance column. Required when
        ``weight_mode="provenance_triple"`` (defaults to ``Provenance``).
        Ignored when weights are imported.
    fixes_cols :
        Legacy mode: columns concatenated into a single intervention with
        empty context. Defaults to Source / Perturbation / Intervention when
        neither ``context_cols`` nor ``intervention_cols`` is given.
    context_cols, intervention_cols :
        Explicit split: context columns form ``NAVExperiment.context``;
        intervention columns form ``NAVExperiment.intervention``. Effective
        ``fixes`` are context overridden by intervention. Cannot be combined
        with ``fixes_cols``.
    fixes_allow_override :
        Legacy ``fixes_cols`` mode only. When ``False`` (default), duplicate
        or inconsistent fixed nodes raise, and an observed node that also
        appears in fixes raises. When ``True``, later columns override
        earlier ones; observed may be stripped from earlier columns. In
        context/intervention mode, override is always on (intervention wins;
        observed is stripped from context and forbidden in intervention).
    node_names :
        Optional network node names (e.g. model primes keys). When given,
        comparative higher/lower ``Outcome range`` uses the level-dependent
        threshold ``1/(2k)`` from :func:`~boolmore.evaluation.agreement.entity_max_level`
        among ``observed`` / ``observed_<int>`` siblings. When omitted,
        Boolean ``k=1`` (``0.5``) is assumed.
    weight_mode :
        ``"imported"`` (default) keeps the CSV weight column.
        ``"provenance_triple"`` recalculates weights in memory per provenance
        from the count of unique ``(context, intervention, observed)`` triples:
        absolute statements get weight ``1``; comparative statements share the
        remainder evenly.
    write_preprocessed :
        When ``True``, and preprocessing would change the on-disk form
        (normalized fixes, added ``Outcome range``, and/or recalculated
        weights), write ``{stem}_preprocessed.csv`` beside the input (always
        overwritten). Default ``False`` so source trees are not littered;
        batch snapshotting opts in. The input file is never modified.

    Notes
    -----
    Raises ``ValueError`` on duplicate experiment ids, invalid outcomes, an
    inconsistent or empty ``Outcome range`` column, a comparative outcome
    that references a missing experiment id, compares a different observed
    node, or lacks the expected reciprocal comparative
    outcome on the referenced experiment, or when the observed node also
    appears in that row's fixes (strict mode) / last fixes column (override
    mode) / intervention columns (context mode).

    When an ``Outcome range`` column is present, each row is checked against
    the range resolved from the outcome column; matching ranges are treated as
    already audited (no rewrite of outcomes). When ``write_preprocessed`` is
    ``True`` and the column is absent and outcomes are not already ``lo,hi``
    strings, or when fixes need normalizing, or when
    ``weight_mode="provenance_triple"``, a ``{stem}_preprocessed.csv`` is
    written beside the input (always overwritten). No file is written when
    ``write_preprocessed`` is ``False``, preprocessing is unnecessary, or the
    input stem already ends with ``_preprocessed``.

    Extra columns (not id / weight / observed / outcome / Outcome range /
    fixes or context/intervention columns) are stored on each experiment as
    ``metadata``, except the ``Notes`` column which is dropped.
    """
    if weight_mode not in _WEIGHT_MODES:
        raise ValueError(
            f"Unknown weight_mode {weight_mode!r}; expected one of "
            f"{sorted(_WEIGHT_MODES)}"
        )

    path = Path(location)
    delimiter = _delimiter_for_path(path)
    node_name_list = list(node_names) if node_names is not None else None
    recalculate_weights = weight_mode == "provenance_triple"

    split_mode = context_cols is not None or intervention_cols is not None
    if split_mode and fixes_cols is not None:
        raise ValueError(
            "Provide either fixes_cols= or context_cols=/intervention_cols=, "
            "not both"
        )
    if split_mode:
        if context_cols is None:
            context_cols = ()
        if intervention_cols is None:
            intervention_cols = ()
        if fixes_allow_override is False:
            raise ValueError(
                "fixes_allow_override=False is not supported with "
                "context_cols/intervention_cols"
            )
        allow_override = True
    else:
        if fixes_cols is None:
            fixes_cols = _DEFAULT_FIXES_COLS
        allow_override = False if fixes_allow_override is None else fixes_allow_override

    with path.open("r", newline="") as file:
        reader = csv.reader(_valid_lines(file), delimiter=delimiter)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Empty NAV data file: {path}") from exc

        headers = [h.strip() for h in headers]
        id_header = _resolve_single_column(headers, id_col, "id")
        weight_header = _resolve_single_column(headers, weight_col, "weight")
        observed_header = _resolve_single_column(headers, observed_col, "observed")
        outcome_header = _resolve_single_column(headers, outcome_col, "outcome")
        provenance_header: str | None = None
        if recalculate_weights:
            provenance_aliases = (
                provenance_col
                if provenance_col is not None
                else _DEFAULT_PROVENANCE_COL
            )
            provenance_header = _resolve_single_column(
                headers, provenance_aliases, "provenance"
            )

        if split_mode:
            context_headers = _resolve_fixes_columns(headers, context_cols)
            intervention_headers = _resolve_fixes_columns(headers, intervention_cols)
            rewrite_headers = context_headers + intervention_headers
        else:
            context_headers = []
            intervention_headers = []
            rewrite_headers = _resolve_fixes_columns(headers, fixes_cols)

        header_index = {name: i for i, name in enumerate(headers)}
        existing_range_idx = _outcome_range_header_index(headers)
        consumed_headers: set[str] = {
            id_header,
            weight_header,
            observed_header,
            outcome_header,
            *rewrite_headers,
        }
        if existing_range_idx is not None:
            consumed_headers.add(headers[existing_range_idx])

        raw_rows: list[list[str]] = []
        outcome_range_strings: list[str] = []
        provenances: list[str] = []
        exps: list[NAVExperiment] = []
        seen_ids: set[int] = set()
        needs_fixes_rewrite = False
        needs_outcome_ranges = False

        for row in reader:
            if len(row) < len(headers):
                row = row + [""] * (len(headers) - len(row))
            raw_rows.append(list(row))

            def cell(name: str) -> str:
                return row[header_index[name]].strip()

            row_id_str = cell(id_header)
            exp_id = int(row_id_str)
            if exp_id in seen_ids:
                raise ValueError(f"Duplicate id {exp_id}")
            seen_ids.add(exp_id)

            for header in rewrite_headers:
                if _fixes_cell_needs_rewrite(row[header_index[header]]):
                    needs_fixes_rewrite = True
                    break

            observed = cell(observed_header)
            raw_outcome = cell(outcome_header)
            outcome = parse_outcome(raw_outcome)
            weight = float(cell(weight_header))
            if provenance_header is not None:
                provenances.append(cell(provenance_header))
            metadata = _row_metadata(
                headers, row, header_index, consumed_headers
            )

            if split_mode:
                context = _merge_fixes(
                    [cell(h) for h in context_headers],
                    row_id=row_id_str or None,
                    allow_override=True,
                )
                intervention = _merge_fixes(
                    [cell(h) for h in intervention_headers],
                    row_id=row_id_str or None,
                    allow_override=True,
                )
                context, intervention = _apply_observed_to_context_intervention(
                    context,
                    intervention,
                    observed,
                    row_id=row_id_str or None,
                )
                exp = NAVExperiment(
                    id=exp_id,
                    observed=observed,
                    outcome=outcome,
                    context=context,
                    intervention=intervention,
                    weight=weight,
                    metadata=metadata,
                )
            else:
                fixes_cells = [cell(h) for h in rewrite_headers]
                fixes = _merge_fixes(
                    fixes_cells,
                    row_id=row_id_str or None,
                    allow_override=allow_override,
                )
                fixes = _apply_observed_to_fixes(
                    fixes,
                    observed,
                    fixes_cells,
                    row_id=row_id_str or None,
                    allow_override=allow_override,
                )
                exp = NAVExperiment(
                    id=exp_id,
                    fixes=fixes,
                    observed=observed,
                    outcome=outcome,
                    weight=weight,
                    metadata=metadata,
                )

            max_level: int | None = None
            if (
                node_name_list is not None
                and isinstance(outcome, ComparativeOutcome)
                and outcome.relation != "same"
            ):
                max_level = entity_max_level(
                    observed, _related_node_names(observed, node_name_list)
                )
            lo, hi = resolve_outcome_range(outcome, max_level=max_level)
            range_str = format_outcome_range(lo, hi)
            outcome_range_strings.append(range_str)

            if existing_range_idx is not None:
                raw_range = row[existing_range_idx].strip()
                if not raw_range:
                    raise ValueError(
                        f"Empty Outcome range (row id={exp_id})"
                    )
                try:
                    provided = parse_outcome(raw_range)
                    provided_lo, provided_hi = resolve_outcome_range(provided)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid Outcome range {raw_range!r} (row id={exp_id})"
                    ) from exc
                provided_str = format_outcome_range(provided_lo, provided_hi)
                if provided_str != range_str:
                    raise ValueError(
                        f"Inconsistent Outcome range (row id={exp_id}): "
                        f"outcome {raw_outcome!r} resolves to {range_str!r}, "
                        f"but Outcome range is {provided_str!r}"
                    )
            elif raw_outcome != range_str:
                needs_outcome_ranges = True

            co_located = [
                (other_exp.id, other_exp.outcome)
                for other_exp in exps
                if (
                    other_exp.context == exp.context
                    and other_exp.intervention == exp.intervention
                    and other_exp.observed == observed
                )
            ]
            check_co_located_outcomes(
                co_located,
                exp_id,
                outcome,
                observed,
                exp.context,
                exp.intervention,
            )

            exps.append(exp)

    exps_by_id = {exp.id: exp for exp in exps}
    for exp in exps:
        if isinstance(exp.outcome, ComparativeOutcome):
            other_id = exp.outcome.other_id
            other = exps_by_id.get(other_id)
            if other is None:
                raise ValueError(
                    f"Comparative outcome for experiment {exp.id} references "
                    f"missing id {other_id}"
                )
            if exp.observed != other.observed:
                raise ValueError(
                    f"Comparative outcome for experiment {exp.id} references "
                    f"id {other_id} with different observed "
                    f"({exp.observed!r} vs {other.observed!r})"
                )
            expected_relation = _COMPARATIVE_INVERSE[exp.outcome.relation]
            if not (
                isinstance(other.outcome, ComparativeOutcome)
                and other.outcome.relation == expected_relation
                and other.outcome.other_id == exp.id
            ):
                if expected_relation == "same":
                    expected_phrase = f"same as {exp.id}"
                else:
                    expected_phrase = f"{expected_relation} than {exp.id}"
                raise ValueError(
                    f"Comparative outcome for experiment {exp.id} "
                    f"({exp.outcome}) expects reciprocal "
                    f"{expected_phrase!r} on experiment {other_id}"
                )

    if recalculate_weights:
        new_weights = _recalculate_weights_by_provenance_triples(exps, provenances)
        exps = [
            _with_weight(exp, weight)
            for exp, weight in zip(exps, new_weights, strict=True)
        ]

    skip_write = path.stem.endswith("_preprocessed")
    needs_write = (
        write_preprocessed
        and (needs_fixes_rewrite or needs_outcome_ranges or recalculate_weights)
        and not skip_write
    )
    if needs_write:
        out_headers = list(headers)
        if existing_range_idx is None:
            out_headers.append(_OUTCOME_RANGE_HEADER)

        weight_idx = header_index[weight_header]
        fixes_indices = {header_index[h] for h in rewrite_headers}
        rewritten_rows: list[list[str]] = []
        for row, range_str, exp in zip(
            raw_rows, outcome_range_strings, exps, strict=True
        ):
            new_row = list(row[: len(headers)])
            if len(new_row) < len(headers):
                new_row = new_row + [""] * (len(headers) - len(new_row))
            for idx in fixes_indices:
                new_row[idx] = _reformat_fixes_cell(new_row[idx])
            if recalculate_weights:
                new_row[weight_idx] = _format_weight(exp.weight)
            if existing_range_idx is None:
                new_row.append(range_str)
            else:
                new_row[existing_range_idx] = range_str
            rewritten_rows.append(new_row)

        preprocessed_path = path.with_name(f"{path.stem}_preprocessed.csv")
        with preprocessed_path.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(out_headers)
            writer.writerows(rewritten_rows)

    return exps
