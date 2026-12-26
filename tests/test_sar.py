"""Models are fitted to data built from known relationships."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import sar


def test_substituent_constants_match_the_published_values():
    assert sar.constants("Cl")["pi"] == 0.71
    assert sar.constants("NO2")["sigma_p"] == 0.78
    assert sar.constants("H")["pi"] == 0.0 == sar.constants("H")["sigma_p"]
    # Electron-withdrawing groups are positive, donating groups negative.
    assert sar.constants("CF3")["sigma_p"] > 0
    assert sar.constants("NH2")["sigma_p"] < 0
    # Lipophilicity ordering down the halogens.
    halogens = [sar.constants(x)["pi"] for x in ("F", "Cl", "Br", "I")]
    assert all(b > a for a, b in zip(halogens, halogens[1:]))


def test_unknown_substituent_raises_a_helpful_error():
    try:
        sar.constants("Xx")
    except KeyError as exc:
        assert "available" in str(exc)
        return
    raise AssertionError("should have raised")


def test_hansch_recovers_the_coefficients_it_was_built_from():
    subs = ["H", "F", "Cl", "Br", "I", "CH3", "C2H5", "CF3", "OCH3", "NO2",
            "CN", "OH", "NH2", "COCH3"]
    X, names = sar.constant_matrix(subs, use=["pi", "sigma_p"])
    rng = np.random.default_rng(0)
    y = 6.0 + 0.85 * X[:, 0] + 1.40 * X[:, 1] + rng.normal(0, 0.06, len(subs))
    model = sar.hansch(X, y, names)
    assert abs(model.coef[0] - 0.85) < 0.12
    assert abs(model.coef[1] - 1.40) < 0.20
    assert model.r2 > 0.95
    assert model.p < 0.001


def test_parabolic_model_finds_the_lipophilicity_optimum():
    pi = np.linspace(-1.5, 3.0, 24)
    rng = np.random.default_rng(1)
    # Peak placed at pi = 1.1 by construction.
    y = 7.0 - 0.9 * (pi - 1.1) ** 2 + rng.normal(0, 0.05, len(pi))
    model = sar.hansch(pi.reshape(-1, 1), y, ["pi"], parabolic_in="pi")
    assert model.pi_optimum is not None
    assert abs(model.pi_optimum - 1.1) < 0.1
    assert model.r2 > 0.98


def test_adjusted_r2_punishes_a_useless_extra_term():
    rng = np.random.default_rng(2)
    pi = rng.normal(size=20)
    y = 6.0 + 0.9 * pi + rng.normal(0, 0.3, 20)
    noise = rng.normal(size=20)
    one = sar.hansch(pi.reshape(-1, 1), y, ["pi"])
    two = sar.hansch(np.column_stack([pi, noise]), y, ["pi", "noise"])
    assert two.r2 >= one.r2                 # r2 can only rise
    assert two.r2_adj <= one.r2_adj         # adjusted r2 does not


def test_free_wilson_recovers_additive_contributions():
    rows, y = [], []
    truth7 = {"H": 0.0, "Cl": 0.80, "CF3": 1.10}
    truth4 = {"H": 0.0, "NEt2": 0.45}
    for s7, v7 in truth7.items():
        for s4, v4 in truth4.items():
            rows.append({"7": s7, "4": s4})
            y.append(6.0 + v7 + v4)
    model = sar.free_wilson(rows, y, reference={"7": "H", "4": "H"})
    assert abs(model.mu - 6.0) < 1e-6
    assert abs(model.contributions["7"]["Cl"] - 0.80) < 1e-6
    assert abs(model.contributions["7"]["CF3"] - 1.10) < 1e-6
    assert abs(model.contributions["4"]["NEt2"] - 0.45) < 1e-6
    assert model.r2 > 0.999


def test_free_wilson_fits_badly_when_positions_interact():
    rows, y = [], []
    for s7, v7 in {"H": 0.0, "Cl": 0.8}.items():
        for s4, v4 in {"H": 0.0, "NEt2": 0.5}.items():
            interaction = 2.0 if (s7 == "Cl" and s4 == "NEt2") else 0.0
            rows.append({"7": s7, "4": s4})
            y.append(6.0 + v7 + v4 + interaction)
    model = sar.free_wilson(rows, y, reference={"7": "H", "4": "H"})
    # A purely additive model cannot reproduce the combination term.
    pred = model.predict({"7": "Cl", "4": "NEt2"})
    assert abs(pred - 9.3) > 0.5


def test_free_wilson_prediction_is_additive():
    rows = [{"7": "H", "4": "H"}, {"7": "Cl", "4": "H"},
            {"7": "H", "4": "NEt2"}, {"7": "Cl", "4": "NEt2"}]
    y = [6.0, 6.8, 6.5, 7.3]
    model = sar.free_wilson(rows, y, reference={"7": "H", "4": "H"})
    assert abs(model.predict({"7": "Cl", "4": "NEt2"}) - 7.3) < 1e-6


def test_matched_pairs_differ_at_exactly_one_position():
    names = ["A", "B", "C", "D"]
    rows = [{"7": "H", "4": "H"}, {"7": "Cl", "4": "H"},
            {"7": "H", "4": "NEt2"}, {"7": "Cl", "4": "NEt2"}]
    y = [6.0, 6.8, 6.5, 7.3]
    pairs = sar.matched_pairs(names, rows, y)
    assert len(pairs) == 4          # A-B, A-C, B-D, C-D, not A-D
    assert all(p.position in ("7", "4") for p in pairs)
    assert not any({p.a, p.b} == {"A", "D"} for p in pairs)


def test_transformation_summary_marks_a_consistent_rule():
    names = ["A", "B", "C", "D"]
    rows = [{"7": "H", "4": "H"}, {"7": "Cl", "4": "H"},
            {"7": "H", "4": "NEt2"}, {"7": "Cl", "4": "NEt2"}]
    y = [6.0, 6.8, 6.5, 7.3]
    summary = sar.transformation_summary(sar.matched_pairs(names, rows, y))
    key = "7: H -> Cl"
    assert summary[key]["n"] == 2
    assert summary[key]["consistent"]
    assert abs(summary[key]["mean"] - 0.8) < 1e-6


def test_activity_cliffs_are_ranked_by_size():
    names = ["A", "B", "C"]
    rows = [{"7": "H"}, {"7": "Cl"}, {"7": "NO2"}]
    y = [6.0, 6.3, 8.5]
    cliffs = sar.activity_cliffs(sar.matched_pairs(names, rows, y),
                                 threshold=1.0)
    assert len(cliffs) == 2
    assert abs(cliffs[0].delta) >= abs(cliffs[1].delta)


def test_resistance_index_of_chloroquine_is_well_above_one():
    assert sar.resistance_index(1.8e-7, 1.5e-8) > 10.0
    assert abs(sar.resistance_index(5e-8, 5e-8) - 1.0) < 1e-12


def test_cross_resistance_detects_when_gains_do_not_carry_across():
    rng = np.random.default_rng(4)
    sensitive = np.linspace(6.0, 9.0, 15)
    carries = sensitive * 0.95 - 0.4 + rng.normal(0, 0.1, 15)
    stalls = 6.2 + 0.1 * sensitive + rng.normal(0, 0.1, 15)
    assert sar.cross_resistance_correlation(sensitive, carries)["gains_carry_across"]
    assert not sar.cross_resistance_correlation(sensitive, stalls)["gains_carry_across"]


def test_diprotic_base_accumulates_far_more_than_monoprotic():
    di = sar.accumulation_ratio(8.1, 10.2)
    mono = sar.accumulation_ratio(8.1)
    assert di > 100 * mono
    # Chloroquine's accumulation into the food vacuole is reported around 10^4.
    assert 1e3 < di < 1e6


def test_a_neutral_compound_does_not_accumulate():
    # A very weak base is barely protonated at either pH.
    assert sar.accumulation_ratio(2.0) < 1.5


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
