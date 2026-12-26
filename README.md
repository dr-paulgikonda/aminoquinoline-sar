# aminoquinoline-sar

Structure-activity analysis for a congeneric series: Hansch and Free-Wilson
models, substituent constants, matched molecular pairs, activity cliffs, and
the resistance arithmetic specific to antimalarial 4-aminoquinolines.

## Install

```
git clone https://github.com/dr-paulgikonda/aminoquinoline-sar
cd aminoquinoline-sar
pip install numpy scipy
```

```
python examples/analyse_series.py
```

A 32-member series analysed four ways. It finds a lipophilicity optimum in the
sensitive strain, and then finds that **the π² coefficient collapses from
−0.96 to 0.02 in the resistant strain while the electronic term holds at
0.87** — so the lipophilic gains are stripped out by efflux and the electronic
ones are not.

## Why this series

Chloroquine resistance is mediated by PfCRT, an efflux transporter in the
parasite's digestive vacuole membrane. That makes the structure-activity
relationship *different* in a resistant strain than in a sensitive one, and it
makes the series instructive: a compound can be optimised into something
excellent against 3D7 and gain nothing against Dd2.

**The resistance index is the response worth modelling, not potency alone.**

```python
sar.resistance_index(ic50_dd2, ic50_3d7)          # 10+ for chloroquine
sar.cross_resistance_correlation(p3d7, pdd2)      # does anything carry across
```

`cross_resistance_correlation` returns the slope and sets `gains_carry_across`.
A slope near 1 means the same determinants drive both strains and optimising on
the sensitive assay is at least not misleading. A slope of 0.44 means it is.

### Weak-base accumulation

```python
sar.accumulation_ratio(pka_1=8.1, pka_2=10.2)     # ~2.5e4
sar.accumulation_ratio(pka_1=8.1)                 # ~1.3e2
```

The 4-aminoquinolines work by concentrating in the acidic food vacuole, where
they block haem detoxification. A **diprotic** base accumulates roughly two
hundred times more steeply than a monoprotic one — which is the structural
reason chloroquine carries both a quinoline nitrogen and a basic side-chain
nitrogen, and why removing either one destroys the compound.

## Hansch

```python
X, names = sar.constant_matrix(["H", "Cl", "CF3", "OCH3"], use=["pi", "sigma_p"])
model = sar.hansch(X, pic50, names, parabolic_in="pi")
print(model.pi_optimum)
```

Returns the equation with standard errors on every coefficient, r², **adjusted
r²**, s, F and p. Adjusted r² is reported because plain r² can only rise when a
term is added — there is a test asserting that a column of pure noise raises r²
and lowers adjusted r².

The parabolic form matters. Activity rises with lipophilicity and then falls,
because a compound too lipophilic to leave the membrane never reaches the
target. The optimum is at −b/2a, and it tells you which substituents are worth
making next.

Tabulated constants: Hansch π, Hammett σ_para and σ_meta, molar refractivity,
Taft Es, for 17 common substituents.

## Free-Wilson

```python
model = sar.free_wilson(rows, pic50, reference={"7": "H", "side chain": "NEt2"})
model.predict({"7": "CF3", "side chain": "NPr2"})
```

Additive per-position contributions, using no physicochemical constants at all.
That is its value: it agrees with Hansch only if the series really is driven by
the properties Hansch assumed, so running both is a check on the first.

**A poor Free-Wilson fit is itself the finding** — it means the positions
interact, and no additive model will describe the series. There is a test for
exactly that case.

The limitation is strict: Free-Wilson can say nothing about a substituent it
has never seen.

## Matched pairs and cliffs

```python
pairs = sar.matched_pairs(names, rows, pic50)
sar.transformation_summary(pairs)      # mean, sd, and whether it is consistent
sar.activity_cliffs(pairs, threshold=1.0)
```

`transformation_summary` marks a transformation as `consistent` only when its
sign holds across every pair it appears in. A consistent transformation is a
design rule; one with a large spread is context dependent, and quoting its mean
is misleading.

Cliffs are where the information is. A position that tolerates every
substituent is not contributing to binding. A position where one atom costs a
log unit is in contact with the target — and is also precisely where any smooth
QSAR model is least trustworthy.

## Tests

```
python tests/test_sar.py
```

Fifteen tests. Substituent constants are asserted against published values and
against orderings that cannot be fudged (π increases down the halogens;
electron-withdrawing groups give positive σ). Hansch recovers coefficients it
was built from, the parabolic fit finds an optimum placed by construction, and
Free-Wilson recovers exact additive contributions and visibly fails when an
interaction term is present.

## Scope

Analysis of activities you already have. No structure handling, no descriptor
calculation from SMILES — Hansch needs tabulated substituent constants and
Free-Wilson needs none, which is the point of both.

## Licence

MIT.
