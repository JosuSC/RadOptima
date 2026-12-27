"""Pruebas del análisis exploratorio de pacientes OpenKBP preparados."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from radoptima.contracts.storage import save_sample
from radoptima.data.analysis import (
    analyze_samples,
    iter_prepared_samples,
    save_exploratory_analysis,
)
from radoptima.entrypoints import cli
from radoptima.reporting.exploratory import generate_exploratory_report


def test_analysis_reports_structure_counts_ptv_volume_and_omits_test_dose(make_sample):
    train = make_sample(seed=1, split="train", missing=("Larynx",))
    validation = make_sample(seed=2, split="validation")
    test = make_sample(seed=3, split="test")
    result = analyze_samples([train, validation, test])

    larynx = result.structure_presence.query("cohort == 'all' and structure == 'Larynx'").iloc[0]
    ptv70 = result.ptv_volumes.query("cohort == 'train' and ptv == 'PTV70'").iloc[0]
    test_dose = result.patient_metrics.query("split == 'test'").iloc[0]

    expected_volume = (
        np.count_nonzero(train.structures["PTV70"]) * np.prod(train.voxel_size_mm) / 1000
    )
    assert (larynx["present"], larynx["missing"], larynx["patients"]) == (2, 1, 3)
    assert ptv70["median_cc"] == pytest.approx(expected_volume)
    assert pd.isna(test_dose["dose_mean_gy"])
    assert pd.isna(test_dose["PTV70_d95_gy"])
    assert set(result.dose_distribution["cohort"]) == {"train", "validation", "all"}
    assert set(result.structure_dose["cohort"]) == {"train", "validation", "all"}


def test_patient_loader_does_not_read_test_dose(make_sample, tmp_path: Path):
    sample = make_sample(seed=4, split="test")
    save_sample(sample, tmp_path / "test" / "pt_4.npz")

    loaded = next(iter_prepared_samples(tmp_path, splits=("test",)))

    assert loaded.dose_gy is None
    assert loaded.patient_id == sample.patient_id
    assert np.array_equal(loaded.structures["PTV70"], sample.structures["PTV70"])


def test_patient_loader_rejects_unknown_splits(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown splits"):
        list(iter_prepared_samples(tmp_path, splits=("unknown",)))


def test_analysis_saves_tables_and_five_result_figures(make_sample, tmp_path: Path):
    analysis = analyze_samples(
        [
            make_sample(seed=1, split="train"),
            make_sample(seed=2, split="validation"),
            make_sample(seed=3, split="test"),
        ]
    )
    table_paths = save_exploratory_analysis(analysis, tmp_path / "tables")
    report_paths = generate_exploratory_report(analysis, tmp_path)

    assert len(table_paths) == 5
    assert (tmp_path / "tables" / "patient_metrics.csv").is_file()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "no se lee ni se calcula dosis del conjunto de test" in report
    assert "Babier" in report
    assert report_paths["report.md"].is_file()


def test_analyze_command_runs_and_writes_numeric_tables(
    make_sample,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from radoptima.data import analysis

    samples = [
        make_sample(seed=10, split="train"),
        make_sample(seed=11, split="validation"),
        make_sample(seed=12, split="test"),
    ]
    monkeypatch.setattr(analysis, "iter_prepared_samples", lambda _path: iter(samples))
    monkeypatch.setattr(
        cli,
        "load_config",
        lambda _config_dir, _overrides: OmegaConf.create(
            {
                "paths": {
                    "data": str(tmp_path / "data"),
                    "results": str(tmp_path / "results"),
                }
            }
        ),
    )

    result = CliRunner().invoke(cli.app, ["analyze"])

    output = tmp_path / "results" / "exploratory_analysis"
    assert result.exit_code == 0, result.output
    assert (output / "tables" / "patient_metrics.csv").is_file()
    assert len(list((output / "figures").glob("*.png"))) == 5
    table = pd.read_csv(output / "tables" / "patient_metrics.csv")
    assert len(table) == 3
    assert table.loc[table["split"] == "test", "dose_mean_gy"].isna().all()
