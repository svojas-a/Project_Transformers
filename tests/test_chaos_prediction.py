import numpy as np
import pandas as pd
import pytest

from statistics.chaos_prediction import (
    bootstrap_prediction_metric_differences,
    build_fold_local_dimension_features,
    build_local_dimension_features,
    build_sensitivity_features,
    build_single_model_sensitivity_features,
    cross_validate_fragility_predictors,
)
from statistics.revision_screening import (
    build_disagreement_targets,
    fit_frozen_screens,
    summarize_seed_count_stability,
)


def make_sensitivity_rows():
    rows = []
    for example_index in range(30):
        for model_variant in ("seed_42", "seed_43", "seed_44"):
            for layer_index in range(2):
                for direction_type in ("random", "dominant"):
                    for direction_index in range(3):
                        rows.append(
                            {
                                "model_variant": model_variant,
                                "example_index": example_index,
                                "layer_index": layer_index,
                                "direction_type": direction_type,
                                "direction_index": direction_index,
                                "directional_gain": (
                                    1.0 + example_index / 20 + direction_index / 10
                                ),
                            }
                        )
    return pd.DataFrame(rows)


def test_sensitivity_features_aggregate_by_example_and_layer():
    features = build_sensitivity_features(make_sensitivity_rows())

    assert len(features) == 30
    assert any("sensitivity_mean_layer_0_random" in col for col in features)
    assert any("sensitivity_seed_std_layer_1_dominant" in col for col in features)
    assert np.isfinite(features.to_numpy()).all()


def test_single_model_features_use_only_requested_seed_and_average_directions():
    rows = make_sensitivity_rows()
    features = build_single_model_sensitivity_features(
        rows,
        model_variant="seed_42",
    )

    assert len(features) == 30
    assert len(features.columns) == 4
    assert all("seed_std" not in column for column in features.columns)
    assert "sensitivity_mean_layer_0_random" in features.columns
    assert features.iloc[0, 0] == pytest.approx(1.0 + 1 / 10)


def test_single_model_features_reject_missing_or_duplicate_rows():
    rows = make_sensitivity_rows()
    with pytest.raises(ValueError, match="No sensitivity rows"):
        build_single_model_sensitivity_features(rows, "seed_45")

    duplicated = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate direction rows"):
        build_single_model_sensitivity_features(duplicated, "seed_42")


def test_disagreement_targets_and_seed_count_stability():
    predictions = {
        "seed_42": {0: 0, 1: 1, 2: ["O", "B"]},
        "seed_43": {0: 0, 1: 0, 2: ["O", "B"]},
        "seed_44": {0: 1, 1: 1, 2: ["O", "I"]},
    }

    target = build_disagreement_targets(predictions)
    assert target.to_dict() == {0: 1, 1: 1, 2: 1}

    stability = summarize_seed_count_stability(predictions)
    assert stability["n_seeds"].tolist() == [2, 3]
    assert stability["mean_unstable_rate"].tolist() == [
        pytest.approx(2 / 3),
        pytest.approx(1.0),
    ]
    assert stability["mean_jaccard_vs_all_seeds"].tolist() == [
        pytest.approx(2 / 3),
        pytest.approx(1.0),
    ]


def test_frozen_screens_fit_calibration_and_score_disjoint_test_examples():
    rng = np.random.default_rng(42)
    calibration_index = pd.Index(
        [f"calibration:{i}" for i in range(120)],
        name="example_index",
    )
    test_index = pd.Index(
        [f"test:{i}" for i in range(100)],
        name="example_index",
    )
    calibration_target = pd.Series(
        [0] * 90 + [1] * 30,
        index=calibration_index,
        dtype=int,
    )
    test_target = pd.Series(
        [0] * 75 + [1] * 25,
        index=test_index,
        dtype=int,
    )

    def features(target, index):
        signal = target.to_numpy(dtype=float)
        return pd.DataFrame(
            {
                "gain": signal + rng.normal(0, 0.1, len(signal)),
                "confidence": signal + rng.normal(0, 0.1, len(signal)),
            },
            index=index,
        )

    calibration = features(calibration_target, calibration_index)
    test = features(test_target, test_index)
    metrics, predictions, differences = fit_frozen_screens(
        calibration,
        calibration_target,
        test,
        test_target,
        {
            "sensitivity_only": ["gain"],
            "confidence_only": ["confidence"],
            "combined": ["gain", "confidence"],
        },
        n_bootstrap=100,
    )

    assert set(metrics["method"]) == {
        "sensitivity_only",
        "confidence_only",
        "combined",
    }
    assert predictions.groupby("method")["example_index"].nunique().eq(100).all()
    assert len(differences) == 6
    assert metrics["roc_auc_ci_lower"].le(metrics["roc_auc"]).all()
    assert metrics["roc_auc"].le(metrics["roc_auc_ci_upper"]).all()


def test_frozen_screens_reject_overlapping_calibration_and_test_indices():
    index = pd.Index([f"example:{i}" for i in range(20)])
    target = pd.Series([0] * 10 + [1] * 10, index=index)
    features = pd.DataFrame({"value": range(20)}, index=index)

    with pytest.raises(ValueError, match="must be disjoint"):
        fit_frozen_screens(
            features,
            target,
            features,
            target,
            {"single": ["value"]},
            n_bootstrap=100,
        )


def test_local_dimension_features_drop_unestimable_layers():
    rows = []
    for example_index in range(30):
        for model_variant in ("seed_42", "seed_43", "seed_44"):
            rows.extend(
                [
                    {
                        "model_variant": model_variant,
                        "example_index": example_index,
                        "layer_index": 0,
                        "local_intrinsic_dimension": np.nan,
                    },
                    {
                        "model_variant": model_variant,
                        "example_index": example_index,
                        "layer_index": 1,
                        "local_intrinsic_dimension": 3.0 + example_index / 100,
                    },
                ]
            )

    features = build_local_dimension_features(pd.DataFrame(rows))

    assert len(features) == 30
    assert all("layer_0" not in column for column in features.columns)
    assert np.isfinite(features.to_numpy()).all()


def test_fold_dimension_features_use_only_training_references():
    rng = np.random.default_rng(42)
    example_indices = pd.Index(range(50), name="example_index")
    clouds = {
        model_variant: {
            0: pd.DataFrame(
                np.ones((50, 3)),
                index=example_indices,
            ),
            1: pd.DataFrame(
                rng.normal(size=(50, 3)),
                index=example_indices,
            ),
        }
        for model_variant in ("seed_42", "seed_43", "seed_44")
    }

    train_features, test_features = build_fold_local_dimension_features(
        clouds,
        example_indices[:40],
        example_indices[40:],
        k=5,
    )

    assert train_features.index.equals(example_indices[:40])
    assert test_features.index.equals(example_indices[40:])
    assert all("layer_0" not in column for column in train_features.columns)
    assert "local_dimension_mean_layer_1" in train_features.columns
    assert np.isfinite(train_features.to_numpy()).all()
    assert np.isfinite(test_features.to_numpy()).all()


def test_cross_validation_keeps_one_out_of_fold_prediction_per_example():
    rng = np.random.default_rng(42)
    n_examples = 60
    index = pd.Index(range(n_examples), name="example_index")
    features = pd.DataFrame(
        {"sensitivity": rng.normal(size=n_examples)},
        index=index,
    )
    targets = pd.DataFrame(
        {
            "example_index": index,
            "output_disagreement": [0] * 45 + [1] * 15,
        }
    )

    metrics, predictions = cross_validate_fragility_predictors(
        features,
        targets,
        {"sensitivity_only": ["sensitivity"]},
        n_splits=3,
    )

    assert set(metrics["method"]) == {
        "sensitivity_only",
        "majority_baseline",
    }
    assert len(predictions) == 2 * n_examples
    assert predictions.groupby("method")["example_index"].nunique().eq(n_examples).all()


def test_cross_validation_rejects_misaligned_example_ids():
    features = pd.DataFrame(
        {"sensitivity": [0.1, 0.2]},
        index=pd.Index([1, 2], name="example_index"),
    )
    targets = pd.DataFrame(
        {
            "example_index": [1, 3],
            "output_disagreement": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="indices do not match"):
        cross_validate_fragility_predictors(
            features,
            targets,
            {"sensitivity_only": ["sensitivity"]},
            n_splits=2,
        )


def test_bootstrap_compares_aligned_oof_predictions():
    rows = []
    for example_index in range(100):
        target = int(example_index >= 80)
        for method, offset in (
            ("sensitivity_only", 0.1),
            ("sensitivity_plus_local_dimension", 0.2),
        ):
            probability = min(0.95, 0.05 + target * 0.7 + offset)
            rows.append(
                {
                    "example_index": example_index,
                    "method": method,
                    "output_disagreement": target,
                    "predicted_probability": probability,
                }
            )

    differences = bootstrap_prediction_metric_differences(
        pd.DataFrame(rows),
        "sensitivity_only",
        "sensitivity_plus_local_dimension",
        n_bootstrap=100,
    )

    assert set(differences["metric"]) == {"roc_auc", "average_precision"}
    assert (differences["ci_lower"] <= differences["difference"]).all()
    assert (differences["difference"] <= differences["ci_upper"]).all()
