"""
A 4-aminoquinoline series analysed four ways: Hansch, Free-Wilson, matched
pairs, and the cross-resistance check that decides which assay the series
should actually be optimised against.

Activities are simulated from a known relationship so each model can be judged
against the truth. Replace the pIC50 columns with your own plate data.

    python examples/analyse_series.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import sar

rng = np.random.default_rng(13)

# Position 7 of the quinoline, position 4 side chain.
SUBS_7 = ["H", "F", "Cl", "Br", "CF3", "CH3", "OCH3", "NO2"]
SIDE_CHAINS = {"NEt2": 0.00, "NMe2": -0.22, "NPr2": 0.18, "OH": -0.65}


def main() -> None:
    names, rows, pi_vals, sigma_vals = [], [], [], []
    for s7 in SUBS_7:
        for sc in SIDE_CHAINS:
            names.append(f"AQ-{s7}-{sc}")
            rows.append({"7": s7, "side chain": sc})
            c = sar.constants(s7)
            pi_vals.append(c["pi"])
            sigma_vals.append(c["sigma_p"])

    pi = np.array(pi_vals)
    sigma = np.array(sigma_vals)
    chain = np.array([SIDE_CHAINS[r["side chain"]] for r in rows])

    # Truth: a lipophilicity optimum near pi = 0.75, a real electronic term,
    # and an additive side-chain contribution.
    p_sens = (7.30 - 0.80 * (pi - 0.75) ** 2 + 1.05 * sigma + chain
              + rng.normal(0, 0.07, len(rows)))
    # In the resistant strain the electronic term still helps, but the
    # lipophilic gains are stripped out by efflux.
    p_res = (6.05 - 0.12 * (pi - 0.75) ** 2 + 0.95 * sigma + 0.3 * chain
             + rng.normal(0, 0.09, len(rows)))

    print(f"{len(rows)} compounds, 8 substituents at position 7 x 4 side "
          "chains\n")

    # ---- 1. Hansch ---------------------------------------------------------
    print("HANSCH ANALYSIS - sensitive strain (3D7)\n")
    X = np.column_stack([pi, sigma])
    linear = sar.hansch(X, p_sens, ["pi", "sigma_p"])
    print("  linear in pi")
    print("  " + linear.equation().replace("\n", "\n  "))

    parab = sar.hansch(X, p_sens, ["pi", "sigma_p"], parabolic_in="pi")
    print("\n  parabolic in pi")
    print("  " + parab.equation().replace("\n", "\n  "))
    print(f"\n  Adding the squared term moves adjusted r2 from "
          f"{linear.r2_adj:.3f} to {parab.r2_adj:.3f}.")
    print("  Activity rises with lipophilicity and then falls: a compound too")
    print("  lipophilic to leave the membrane never reaches the vacuole.")
    print(f"  The optimum sits at pi = {parab.pi_optimum:.2f}, so substituents")
    bracket = [s for s in SUBS_7
               if abs(sar.constants(s)["pi"] - parab.pi_optimum) < 0.3]
    print(f"  near it ({', '.join(bracket)}) are the ones to explore.")

    # ---- 2. Free-Wilson ----------------------------------------------------
    print("\n\nFREE-WILSON ANALYSIS - sensitive strain\n")
    fw = sar.free_wilson(rows, p_sens, reference={"7": "H", "side chain": "NEt2"})
    print("  " + fw.report().replace("\n", "\n  "))
    print(f"\n  Free-Wilson uses no physicochemical constants at all, so it")
    print("  agrees with Hansch only if the series really is driven by the")
    print("  properties Hansch assumed. Here r2 is "
          f"{fw.r2:.3f} against {parab.r2:.3f},")
    print("  and the two agree on the ranking.")

    # ---- 3. Matched pairs --------------------------------------------------
    print("\n\nMATCHED MOLECULAR PAIRS\n")
    pairs = sar.matched_pairs(names, rows, p_sens)
    summary = sar.transformation_summary(pairs)
    print(f"  {len(pairs)} single-point pairs, "
          f"{len(summary)} distinct transformations\n")
    print(f"  {'transformation':<34}{'n':>3}{'mean':>8}{'sd':>7}  rule?")
    ranked = sorted(summary.items(), key=lambda kv: -abs(kv[1]["mean"]))
    for key, st in ranked[:8]:
        rule = "consistent" if st["consistent"] else "context dependent"
        print(f"  {key:<34}{st['n']:3d}{st['mean']:+8.2f}{st['sd']:7.2f}  "
              f"{rule}")

    cliffs = sar.activity_cliffs(pairs, threshold=0.8)
    print(f"\n  {len(cliffs)} activity cliffs above 0.8 log units:")
    for c in cliffs[:5]:
        print(f"    {c}")
    print("\n  A position that tolerates every substituent is not contributing")
    print("  to binding. A position where one change costs a log unit is in")
    print("  contact with the target — and is exactly where a smooth QSAR")
    print("  model will be least trustworthy.")

    # ---- 4. Cross-resistance ------------------------------------------------
    print("\n\nCROSS-RESISTANCE - does any of this survive in Dd2?\n")
    cross = sar.cross_resistance_correlation(p_sens, p_res)
    for k, v in cross.items():
        shown = f"{v:>12.4g}" if isinstance(v, float) else f"{str(v):>12s}"
        print(f"  {k:<22s}{shown}")

    best = int(np.argmax(p_sens))
    worst = int(np.argmin(p_sens))
    print(f"\n  best in 3D7:  {names[best]}  pIC50 {p_sens[best]:.2f} "
          f"-> Dd2 {p_res[best]:.2f},  RI "
          f"{10 ** (p_sens[best] - p_res[best]):5.1f}")
    print(f"  worst in 3D7: {names[worst]}  pIC50 {p_sens[worst]:.2f} "
          f"-> Dd2 {p_res[worst]:.2f},  RI "
          f"{10 ** (p_sens[worst] - p_res[worst]):5.1f}")

    if not cross["gains_carry_across"]:
        print(f"\n  The slope is {cross['slope']:.2f}. Potency gained in the")
        print("  sensitive strain does not carry across. Running the Hansch")
        print("  analysis again on the resistant strain shows why:")
        rp = sar.hansch(X, p_res, ["pi", "sigma_p"], parabolic_in="pi")
        print("\n  " + rp.equation().replace("\n", "\n  "))
        print(f"\n  The pi^2 coefficient falls from {parab.coef[-1]:.2f} to "
              f"{rp.coef[-1]:.2f} while the")
        print(f"  electronic term holds at {rp.coef[1]:.2f}. The lipophilic "
              "contribution is")
        print("  stripped out by PfCRT efflux; the electronic contribution is")
        print("  not. Optimise sigma, and make Dd2 the primary assay.")


if __name__ == "__main__":
    main()
