"""Tests for NAV experiment import (TSV/CSV + column mapping)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from boolmore.experiment import NAVExperiment, merge_assignments
from boolmore.io.nav import (
    cross_group_comparative_ids,
    experiment_group_by_id,
    experiment_ids_by_column,
    experiment_ids_where,
    experiment_provenance_by_id,
    ids_with_partners_in_subset,
    import_NAV_exps,
    reweight_by_provenance_triples,
)
from boolmore.outcome import ComparativeOutcome


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_nav_experiment_fixes_cached_from_context_intervention():
    context = (("A", 0), ("B", 1))
    intervention = (("B", 0), ("C", 1))
    exp = NAVExperiment(
        id=1,
        observed="X",
        outcome="ON",
        context=context,
        intervention=intervention,
        weight=1.0,
    )
    expected = merge_assignments(context, intervention)
    assert exp.fixes == expected
    assert exp.fixes is exp._fixes
    assert exp.fixes == expected


def test_nav_experiment_fixes_alias_cached():
    fixes = (("A", 1), ("B", 0))
    exp = NAVExperiment(id=1, observed="X", outcome="ON", weight=1.0, fixes=fixes)
    assert exp.context == ()
    assert exp.intervention == fixes
    assert exp.fixes == merge_assignments((), fixes)
    assert exp.fixes is exp._fixes


def test_import_tsv_default_mapping(tmp_path: Path):
    tsv = _write(
        tmp_path / "data.tsv",
        "ID\tScore\tSource\tPerturbation\tObserved node\tCategorization\n"
        "1\t1.0\tA=1\tB KO\tC\tOFF\n"
        "2\t0.5\t\tD CA\tE\tON\n",
    )

    exps = import_NAV_exps(tsv)

    assert exps == [
        NAVExperiment(
            id=1,
            fixes=(("A", 1), ("B", 0)),
            observed="C",
            outcome="OFF",
            weight=1.0,
        ),
        NAVExperiment(
            id=2,
            fixes=(("D", 1),),
            observed="E",
            outcome="ON",
            weight=0.5,
        ),
    ]


def test_import_writes_preprocessed_csv(tmp_path: Path):
    tsv = _write(
        tmp_path / "data.tsv",
        "ID\tScore\tSource\tPerturbation\tObserved node\tCategorization\n"
        "1\t1.0\tA=1\tB KO, C CA\tD\tSome\n",
    )
    preprocessed = tmp_path / "data_preprocessed.csv"
    assert not preprocessed.exists()

    from_tsv = import_NAV_exps(tsv, write_preprocessed=True)
    assert preprocessed.exists()
    assert from_tsv[0].outcome == "Some"

    with preprocessed.open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == [
        "ID",
        "Score",
        "Source",
        "Perturbation",
        "Observed node",
        "Categorization",
        "Outcome range",
    ]
    assert rows[1][2] == "A=1"
    assert rows[1][3] == "B=0,C=1"
    assert rows[1][5] == "Some"
    assert rows[1][6] == "0.25,0.75"

    from_pre = import_NAV_exps(preprocessed)
    assert from_pre == from_tsv
    assert not (tmp_path / "data_preprocessed_preprocessed.csv").exists()


def test_import_default_skips_preprocessed_write(tmp_path: Path):
    tsv = _write(
        tmp_path / "data.tsv",
        "ID\tScore\tSource\tPerturbation\tObserved node\tCategorization\n"
        "1\t1.0\tA=1\tB KO, C CA\tD\tSome\n",
    )

    exps = import_NAV_exps(tsv)
    assert exps[0].outcome == "Some"
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_preprocessed_csv_always_overwritten(tmp_path: Path):
    tsv = _write(
        tmp_path / "data.tsv",
        "ID\tScore\tSource\tPerturbation\tObserved node\tCategorization\n"
        "1\t1.0\t\tX KO\tY\tOFF\n",
    )
    preprocessed = _write(tmp_path / "data_preprocessed.csv", "sentinel\n")

    import_NAV_exps(tsv, write_preprocessed=True)

    text = preprocessed.read_text(encoding="utf-8")
    assert "sentinel" not in text
    assert "Outcome range" in text
    assert "0.0,0.0" in text


def test_canonical_input_skips_preprocessed_write(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        '1,1.0,,B=0,C,"0.0,0.0"\n',
    )

    exps = import_NAV_exps(csv_path)
    assert exps[0].outcome == (0.0, 0.0)
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_range_string_outcome_parses_to_tuple(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        '1,1.0,A=1,,B,"0.5,1.0"\n',
    )

    exps = import_NAV_exps(csv_path)
    assert exps[0].outcome == (0.5, 1.0)
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_consistent_outcome_range_column_skips_write(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Outcome range\n"
        '1,1.0,,B=0,C,OFF,"0.0,0.0"\n'
        '2,1.0,A=1,,D,Some,"0.25,0.75"\n',
    )

    exps = import_NAV_exps(csv_path)
    assert exps[0].outcome == "OFF"
    assert exps[1].outcome == "Some"
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_mismatched_outcome_range_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Outcome range\n"
        '1,1.0,,B=0,C,ON,"0.0,0.0"\n',
    )

    with pytest.raises(ValueError, match=r"Inconsistent Outcome range \(row id=1\)"):
        import_NAV_exps(csv_path)


def test_empty_outcome_range_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Outcome range\n"
        "1,1.0,,B=0,C,ON,\n",
    )

    with pytest.raises(ValueError, match=r"Empty Outcome range \(row id=1\)"):
        import_NAV_exps(csv_path)


def test_normalized_header_aliases(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "id,score,source,perturbation,Observed_Node,value\n"
        "3,2.0,S=0,T=1,U,OFF/Some\n",
    )

    exps = import_NAV_exps(csv_path)
    assert exps == [
        NAVExperiment(
            id=3,
            fixes=(("S", 0), ("T", 1)),
            observed="U",
            outcome="OFF/Some",
            weight=2.0,
        )
    ]


def test_custom_fixes_cols_merge(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Signals,Extra,Observed node,Categorization\n"
        "1,1.0,A=1,B=0,C,ON\n",
    )

    exps = import_NAV_exps(
        csv_path,
        fixes_cols=("Signals", "Extra"),
    )
    assert exps[0].fixes == (("A", 1), ("B", 0))


def test_dash_only_fixes_cell_is_empty(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,-,B=1,C,ON\n"
        "2,1.0,A=0,-,D,OFF\n",
    )

    exps = import_NAV_exps(csv_path)
    assert exps[0].fixes == (("B", 1),)
    assert exps[1].fixes == (("A", 0),)


def test_duplicate_node_in_fixes_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Signals,Observed node,Categorization\n"
        "1,1.0,A=1,A=1,B,ON\n",
    )

    with pytest.raises(ValueError, match="Duplicate node 'A'"):
        import_NAV_exps(csv_path, fixes_cols=("Source", "Signals"))


def test_duplicate_id_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,A=1,,B,ON\n"
        "1,0.5,C=0,,D,OFF\n",
    )

    with pytest.raises(ValueError, match="Duplicate id 1"):
        import_NAV_exps(csv_path)


def test_observed_in_fixes_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,A=1,B=0,A,ON\n",
    )

    with pytest.raises(
        ValueError,
        match="Node 'A' appears in both fixes and observed",
    ):
        import_NAV_exps(csv_path)


def test_inconsistent_node_in_fixes_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Signals,Observed node,Categorization\n"
        "1,1.0,A=1,A=0,B,ON\n",
    )

    with pytest.raises(ValueError, match="Inconsistent fixes for node 'A'"):
        import_NAV_exps(csv_path, fixes_cols=("Source", "Signals"))


def test_override_later_column_wins(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Base,Intervention,Observed node,Categorization\n"
        "1,1.0,A=1,A=0,B,ON\n",
    )

    exps = import_NAV_exps(
        csv_path,
        fixes_cols=("Base", "Intervention"),
        fixes_allow_override=True,
    )
    assert exps[0].fixes == (("A", 0),)


def test_override_agreeing_duplicate_kept_once(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Base,Extra,Observed node,Categorization\n"
        "1,1.0,A=1,A=1,B,ON\n",
    )

    exps = import_NAV_exps(
        csv_path,
        fixes_cols=("Base", "Extra"),
        fixes_allow_override=True,
    )
    assert exps[0].fixes == (("A", 1),)


def test_override_strips_observed_from_earlier_column(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Base,Intervention,Observed node,Categorization\n"
        '1,1.0,"A=1,B=0",C=1,A,ON\n',
    )

    exps = import_NAV_exps(
        csv_path,
        fixes_cols=("Base", "Intervention"),
        fixes_allow_override=True,
    )
    assert exps[0].fixes == (("B", 0), ("C", 1))
    assert exps[0].observed == "A"


def test_override_observed_in_last_column_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Base,Intervention,Observed node,Categorization\n"
        "1,1.0,B=0,A=1,A,ON\n",
    )

    with pytest.raises(
        ValueError,
        match="last fixes column",
    ):
        import_NAV_exps(
            csv_path,
            fixes_cols=("Base", "Intervention"),
            fixes_allow_override=True,
        )


def test_override_same_cell_duplicate_still_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Base,Intervention,Observed node,Categorization\n"
        '1,1.0,"A=1,A=0",,B,ON\n',
    )

    with pytest.raises(ValueError, match="Duplicate node 'A'"):
        import_NAV_exps(
            csv_path,
            fixes_cols=("Base", "Intervention"),
            fixes_allow_override=True,
        )


def test_context_intervention_split_and_override(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Culture,Drug,Observed node,Categorization\n"
        '1,1.0,"A=0,B=1","A=1,C=1",X,ON\n',
    )

    exps = import_NAV_exps(
        csv_path,
        context_cols=("Culture",),
        intervention_cols=("Drug",),
    )
    assert exps[0].context == (("A", 0), ("B", 1))
    assert exps[0].intervention == (("A", 1), ("C", 1))
    assert exps[0].fixes == (("A", 1), ("B", 1), ("C", 1))


def test_import_keeps_metadata_except_notes(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Culture Signals,Drug treatment/intervention,"
        "Observed node,Value,Cell line,Culture notes,Provenance,Notes\n"
        "1,1.0,EGF=1,Erlotinib=1,AKT,1,BT474,full,P1,long free text\n",
    )

    exps = import_NAV_exps(
        csv_path,
        id_col="ID",
        weight_col="Score",
        observed_col="Observed node",
        outcome_col="Value",
        context_cols=("Culture Signals",),
        intervention_cols=("Drug treatment/intervention",),
    )

    assert exps[0].metadata == {
        "Cell line": "BT474",
        "Culture notes": "full",
        "Provenance": "P1",
    }
    assert "Notes" not in exps[0].metadata


def test_context_strips_observed_node(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Culture,Drug,Observed node,Categorization\n"
        '1,1.0,"A=1,B=0",C=1,A,ON\n',
    )

    exps = import_NAV_exps(
        csv_path,
        context_cols=("Culture",),
        intervention_cols=("Drug",),
    )
    assert exps[0].context == (("B", 0),)
    assert exps[0].intervention == (("C", 1),)
    assert exps[0].fixes == (("B", 0), ("C", 1))


def test_observed_in_intervention_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Culture,Drug,Observed node,Categorization\n"
        "1,1.0,B=0,A=1,A,ON\n",
    )

    with pytest.raises(ValueError, match="intervention and observed"):
        import_NAV_exps(
            csv_path,
            context_cols=("Culture",),
            intervention_cols=("Drug",),
        )


def test_ambiguous_single_column_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Score Alias,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,2.0,,,N,OFF\n",
    )

    with pytest.raises(ValueError, match="Ambiguous columns for 'weight'"):
        import_NAV_exps(csv_path, weight_col=("Score", "Score Alias"))


def test_missing_required_column_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node\n"
        "1,1.0,,,N\n",
    )

    with pytest.raises(ValueError, match="No column found for 'outcome'"):
        import_NAV_exps(csv_path)


def test_intervention_alias_in_default_fixes(tmp_path: Path):
    tsv = _write(
        tmp_path / "data.tsv",
        "ID\tScore\tSource\tIntervention\tObserved Node\tValue\n"
        "1\t1.0\t\tFoo KO\tBar\tOFF\n",
    )

    exps = import_NAV_exps(tsv)
    assert exps[0].fixes == (("Foo", 0),)
    assert exps[0].observed == "Bar"
    assert exps[0].outcome == "OFF"


def test_invalid_outcome_raises_at_import(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,,,N,MAYBE\n",
    )

    with pytest.raises(ValueError, match="Unexpected experiment outcome"):
        import_NAV_exps(csv_path)


def test_import_absolute_plus_comparative_same_fixes_ok(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,,,B,Some\n"
        "2,1.0,A=1,,B,higher than 3\n"
        "3,1.0,,,B,lower than 2\n"
        "4,1.0,,,B,same as 5\n"
        "5,1.0,A=1,,B,same as 4\n",
    )

    exps = import_NAV_exps(csv_path)
    assert len(exps) == 5
    assert exps[0].outcome == "Some"
    assert exps[3].outcome == ComparativeOutcome(relation="same", other_id=5)
    assert exps[4].outcome == ComparativeOutcome(relation="same", other_id=4)


def test_import_duplicate_absolute_same_fixes_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,,,B,ON\n"
        "2,1.0,,,B,OFF\n",
    )

    with pytest.raises(ValueError, match="non-comparative outcomes"):
        import_NAV_exps(csv_path)


def test_import_comparative_outcomes(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,A=1,,B,higher than 2\n"
        "2,1.0,,,B,lower than 1\n"
        "3,0.5,A=0,,C,same as 4\n"
        "4,0.5,,,C,same as 3\n",
    )

    exps = import_NAV_exps(csv_path, write_preprocessed=True)
    assert exps[0].outcome == ComparativeOutcome(relation="higher", other_id=2)
    assert exps[1].outcome == ComparativeOutcome(relation="lower", other_id=1)
    assert exps[2].outcome == ComparativeOutcome(relation="same", other_id=4)
    assert exps[3].outcome == ComparativeOutcome(relation="same", other_id=3)

    preprocessed = tmp_path / "data_preprocessed.csv"
    assert preprocessed.exists()
    with preprocessed.open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows[1][5] == "higher than 2"
    assert rows[1][6] == "0.5,1.0"
    assert rows[2][6] == "0.5,1.0"
    assert rows[3][5] == "same as 4"
    assert rows[3][6] == "0.0,0.0"
    assert rows[4][5] == "same as 3"
    assert rows[4][6] == "0.0,0.0"


def test_import_comparative_outcome_range_uses_entity_max_level(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,A=1,,Proliferation,higher than 2\n"
        "2,1.0,,,Proliferation,lower than 1\n"
        "3,1.0,A=0,,B,higher than 4\n"
        "4,1.0,,,B,lower than 3\n",
    )

    import_NAV_exps(
        csv_path,
        node_names=[
            "A",
            "B",
            "Proliferation_1",
            "Proliferation_2",
            "Proliferation_3",
            "Proliferation_4",
        ],
        write_preprocessed=True,
    )

    preprocessed = tmp_path / "data_preprocessed.csv"
    assert preprocessed.exists()
    with preprocessed.open(newline="") as f:
        rows = list(csv.reader(f))
    # Proliferation k=4 → 1/(2*4)=0.125; Boolean B → 0.5
    assert rows[1][6] == "0.125,1.0"
    assert rows[2][6] == "0.125,1.0"
    assert rows[3][6] == "0.5,1.0"
    assert rows[4][6] == "0.5,1.0"


def test_comparative_consistent_outcome_range(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Outcome range\n"
        '1,1.0,A=1,,B,higher than 2,"0.5,1.0"\n'
        '2,1.0,,,B,lower than 1,"0.5,1.0"\n'
        '3,1.0,A=0,,C_avg,same as 4,"0.0,0.0"\n'
        '4,1.0,,,C_avg,same as 3,"0.0,0.0"\n',
    )

    exps = import_NAV_exps(csv_path)
    assert exps[0].outcome == ComparativeOutcome(relation="higher", other_id=2)
    assert exps[2].outcome == ComparativeOutcome(relation="same", other_id=4)
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_comparative_consistent_outcome_range_with_max_level(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Outcome range\n"
        '1,1.0,A=1,,Proliferation,higher than 2,"0.125,1.0"\n'
        '2,1.0,,,Proliferation,lower than 1,"0.125,1.0"\n',
    )

    exps = import_NAV_exps(
        csv_path,
        node_names=[
            "Proliferation_1",
            "Proliferation_2",
            "Proliferation_3",
            "Proliferation_4",
        ],
    )
    assert exps[0].outcome == ComparativeOutcome(relation="higher", other_id=2)
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_comparative_mismatched_outcome_range_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Outcome range\n"
        '1,1.0,A=1,,B,higher than 2,"0.0,0.0"\n'
        '2,1.0,,,B,lower than 1,"1.0,1.0"\n',
    )

    with pytest.raises(ValueError, match=r"Inconsistent Outcome range \(row id=1\)"):
        import_NAV_exps(csv_path)


def test_comparative_missing_other_id_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,,,N,higher than 99\n",
    )

    with pytest.raises(ValueError, match="missing id 99"):
        import_NAV_exps(csv_path)


def test_comparative_different_observed_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,A=1,,B,higher than 2\n"
        "2,1.0,,,C,lower than 1\n",
    )

    with pytest.raises(ValueError, match=r"different observed \('B' vs 'C'\)"):
        import_NAV_exps(csv_path)


def test_comparative_missing_reciprocal_higher_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,A=1,,B,higher than 2\n"
        "2,1.0,,,B,OFF\n",
    )

    with pytest.raises(
        ValueError,
        match=r"expects reciprocal 'lower than 1' on experiment 2",
    ):
        import_NAV_exps(csv_path)


def test_comparative_missing_reciprocal_same_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,A=1,,B,same as 2\n"
        "2,1.0,,,B,OFF\n",
    )

    with pytest.raises(
        ValueError,
        match=r"expects reciprocal 'same as 1' on experiment 2",
    ):
        import_NAV_exps(csv_path)


def test_weight_mode_imported_keeps_csv_weights(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Provenance\n"
        '1,0.25,A=1,,B,"0.0,0.0",P1\n'
        '2,0.75,,,C,"1.0,1.0",P1\n',
    )

    exps = import_NAV_exps(csv_path, weight_mode="imported")
    assert [exp.weight for exp in exps] == [0.25, 0.75]
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_provenance_triple_weights_mixed_and_writes_preprocessed(tmp_path: Path):
    # Unique triples: (A=1,B), (A=0,B), (C=0,B), (A=1 C=1,B) → N=4
    # Absolute: 1; comparative: 4; remaining = 3 → each comp gets 0.75
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Provenance\n"
        "1,9.0,A=1,,B,ON,Fig1\n"
        "2,9.0,A=0,,B,higher than 3,Fig1\n"
        "3,9.0,C=0,,B,lower than 2,Fig1\n"
        "4,9.0,A=0,,B,higher than 5,Fig1\n"
        "5,9.0,\"A=1,C=1\",,B,lower than 4,Fig1\n",
    )
    original = csv_path.read_bytes()

    exps = import_NAV_exps(
        csv_path,
        weight_mode="provenance_triple",
        write_preprocessed=True,
    )
    assert [exp.weight for exp in exps] == pytest.approx([1.0, 0.75, 0.75, 0.75, 0.75])
    assert sum(exp.weight for exp in exps) == pytest.approx(4.0)
    assert csv_path.read_bytes() == original

    preprocessed = tmp_path / "data_preprocessed.csv"
    assert preprocessed.exists()
    with preprocessed.open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0][1] == "Score"
    assert [row[1] for row in rows[1:]] == ["1", "0.75", "0.75", "0.75", "0.75"]


def test_provenance_triple_default_skips_preprocessed_write(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Provenance\n"
        "1,9.0,A=1,,B,ON,Fig1\n"
        "2,9.0,A=0,,B,higher than 3,Fig1\n"
        "3,9.0,C=0,,B,lower than 2,Fig1\n",
    )

    exps = import_NAV_exps(csv_path, weight_mode="provenance_triple")
    assert [exp.weight for exp in exps] == pytest.approx([1.0, 1.0, 1.0])
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_provenance_triple_weights_comparative_only(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,Provenance\n"
        "1,0.0,A=1,,B,higher than 2,OnlyComp\n"
        "2,0.0,A=0,,B,lower than 1,OnlyComp\n"
        "3,0.0,C=1,,B,higher than 4,OnlyComp\n"
        "4,0.0,C=0,,B,lower than 3,OnlyComp\n",
    )

    exps = import_NAV_exps(csv_path, weight_mode="provenance_triple")
    # 4 unique triples, 0 absolute → each of 4 comps gets 1.0
    assert [exp.weight for exp in exps] == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert not (tmp_path / "data_preprocessed.csv").exists()


def test_provenance_triple_missing_column_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,,,N,OFF\n",
    )

    with pytest.raises(ValueError, match="No column found for 'provenance'"):
        import_NAV_exps(csv_path, weight_mode="provenance_triple")


def test_provenance_triple_on_preprocessed_input_skips_write(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data_preprocessed.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization,"
        "Provenance,Outcome range\n"
        '1,9.0,A=1,,B,ON,P,"1.0,1.0"\n'
        '2,9.0,A=0,,B,higher than 3,P,"0.5,1.0"\n'
        '3,9.0,,,B,lower than 2,P,"0.5,1.0"\n',
    )

    exps = import_NAV_exps(
        csv_path,
        weight_mode="provenance_triple",
        write_preprocessed=True,
    )
    # N=3 triples, 1 abs, 2 comps → comps share 2 → weight 1 each
    assert [exp.weight for exp in exps] == pytest.approx([1.0, 1.0, 1.0])
    assert not (tmp_path / "data_preprocessed_preprocessed.csv").exists()


def test_unknown_weight_mode_raises(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "ID,Score,Source,Perturbation,Observed node,Categorization\n"
        "1,1.0,,,N,OFF\n",
    )

    with pytest.raises(ValueError, match="Unknown weight_mode"):
        import_NAV_exps(csv_path, weight_mode="nope")  # type: ignore[arg-type]


def test_experiment_id_column_helpers(tmp_path: Path):
    csv_path = _write(
        tmp_path / "data.csv",
        "id,Weight,Cell line,Provenance,Observed node,Value,"
        "Culture Signals,Drug treatment/intervention\n"
        "1,1.0,BT474,P1,AKT,1,EGF=1,\n"
        "2,1.0,MCF7,P1,AKT,1,EGF=1,\n"
        "3,1.0,BT474,P2,ERK_1,0,EGF=1,Erlotinib=1\n",
    )

    assert experiment_ids_where(csv_path, "Cell line", "BT474", id_col="id") == [1, 3]
    assert experiment_ids_by_column(csv_path, "Cell line", id_col="id") == {
        "BT474": [1, 3],
        "MCF7": [2],
    }
    assert experiment_group_by_id(csv_path, "Cell line", id_col="id") == {
        1: "BT474",
        2: "MCF7",
        3: "BT474",
    }
    assert experiment_provenance_by_id(csv_path, id_col="id") == {
        1: "P1",
        2: "P1",
        3: "P2",
    }


def test_cross_group_and_dangling_comparative_helpers():
    exps = [
        NAVExperiment(id=1, observed="B", outcome="ON", weight=1.0, fixes=(("A", 1),)),
        NAVExperiment(
            id=2,
            observed="B",
            outcome=ComparativeOutcome("higher", 3),
            weight=1.0,
            fixes=(("A", 0),),
        ),
        NAVExperiment(
            id=3,
            observed="B",
            outcome=ComparativeOutcome("lower", 2),
            weight=1.0,
            fixes=(("C", 0),),
        ),
        NAVExperiment(
            id=4,
            observed="B",
            outcome=ComparativeOutcome("higher", 5),
            weight=1.0,
            fixes=(("D", 1),),
        ),
        NAVExperiment(
            id=5,
            observed="B",
            outcome=ComparativeOutcome("lower", 4),
            weight=1.0,
            fixes=(("D", 0),),
        ),
    ]
    id_to_group = {1: "X", 2: "X", 3: "Y", 4: "X", 5: "X"}

    assert cross_group_comparative_ids(exps, id_to_group) == {2, 3}
    assert ids_with_partners_in_subset(exps, [1, 2, 4, 5]) == [1, 4, 5]
    assert ids_with_partners_in_subset(exps, [1, 4, 5]) == [1, 4, 5]
    assert ids_with_partners_in_subset(exps, [2, 3]) == [2, 3]


def test_reweight_by_provenance_triples_after_filter():
    # Same setup as mixed provenance test: drop one comparative pair (4,5).
    # Remaining: triples (A=1,B), (A=0,B), (C=0,B) → N=3; 1 abs, 2 comps → share 1.
    exps = [
        NAVExperiment(id=1, observed="B", outcome="ON", weight=9.0, fixes=(("A", 1),)),
        NAVExperiment(
            id=2,
            observed="B",
            outcome=ComparativeOutcome("higher", 3),
            weight=9.0,
            fixes=(("A", 0),),
        ),
        NAVExperiment(
            id=3,
            observed="B",
            outcome=ComparativeOutcome("lower", 2),
            weight=9.0,
            fixes=(("C", 0),),
        ),
        NAVExperiment(
            id=4,
            observed="B",
            outcome=ComparativeOutcome("higher", 5),
            weight=9.0,
            fixes=(("A", 0),),
        ),
        NAVExperiment(
            id=5,
            observed="B",
            outcome=ComparativeOutcome("lower", 4),
            weight=9.0,
            fixes=(("A", 1), ("C", 1)),
        ),
    ]
    provenances = ["Fig1"] * 5
    full = reweight_by_provenance_triples(exps, provenances)
    assert [e.weight for e in full] == pytest.approx([1.0, 0.75, 0.75, 0.75, 0.75])

    kept = [exps[0], exps[1], exps[2]]
    subset = reweight_by_provenance_triples(kept, ["Fig1", "Fig1", "Fig1"])
    assert [e.weight for e in subset] == pytest.approx([1.0, 1.0, 1.0])
    assert subset[0].outcome == "ON"
