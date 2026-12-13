# Method notes

[Overview](../README.md) · [Numerical verification](verification.md)

## A shared cutoff for two controls

Use one feature at a time. T denotes the target group. H and A are two reference groups, motivated by tissue from healthy donors and patient-normal tissue. The letters describe roles in an artificial example. All observations and group identifiers in this distribution are generated.

For direction $u$ equal to +1 or −1, multiply all three groups by $u$. Sort the $N$ target values. At the $i$th value, count each control group's fraction **strictly below** that value. Equality belongs to the positive class. A control score equal to the cutoff therefore contributes no specificity. Multiple equal target values keep their rank probabilities.

Imagine drawing $m$ of the $N$ targets uniformly without replacement, then using the $k$th smallest value. Exactly $k-1$ selected targets must precede rank $i$ and $m-k$ must follow it. This gives

$$
w_i=\frac{\binom{i-1}{k-1}\binom{N-i}{m-k}}{\binom{N}{m}},
\qquad k\le i\le N-m+k.
$$

The main synthetic design uses $N=29$, $m=20$ and $k=3$. The [two-row demo](../src/demo.py) sets $m=k=1$ so every step can be checked by hand. These target values all come from **training**. The final classifier threshold uses a separate set of rows.

For a fixed direction, reversed averaging minus M2 is

$$
\frac{\sum_i w_i |H_i-A_i|-\left|\sum_i w_i (H_i-A_i)\right|}{2}\ge 0.
$$

The difference vanishes if one group is always at least as specific as the other on the support. If the ordering switches strictly, the gap is positive. Maximizing separately over the two directions preserves the inequality. The fixed-direction identity cannot be applied across different maximizing directions. A larger feature score in one rule does not predict a better classifier.

[Matrix scoring](../src/m2.py) uses integer count denominators and computes the cutoff distribution analytically. [Small exact examples](../src/m2_math.py) and [enumeration tests](../tests/test_selectors.py) provide an independent check. Call `score(t, h, a)` on three finite, aligned, two-dimensional training arrays. `.best("m2")` and `.best("reversed")` return per-column scores and signs. `.audit(j, t, h, a)` reports both directional curves for column `j`.

## What is held fixed

The synthetic comparison has three training designs with a single control source and three with two control sources. It keeps each generated group's rows together during role assignment. Distinct target and control rows may intentionally share a group identifier. The design checks this pairing before calibration and evaluation.

- **Preprocessing** removes training columns with more than 10% missing values or no variation. Fit medians and scaling parameters on training rows alone. Learn subdraw eligibility and imputation again within each subdraw.
- **M1** counts joint, same-direction top-50 membership across synchronized draws. Unavailable columns get zero votes. The denominator includes every scheduled draw. A separate rule takes the smaller of the two marginal vote rates.
- **Comparators** include pooled effect, minimum signed effect, minimum source AUC, alternative rank weights, fixed intersection, ordered means, ridge coefficient ranking, elastic-net entry, seeded random panels and artificial source labels. The latter affect selection alone.
- **Ties** use scores rounded to 12 decimal places followed by a deterministic hash of a seed and feature ID. Directional ties use the pooled difference sign, then the positive direction for zero. Actual cutoff comparisons use full precision.
- **Panel size** is ten for the main comparison. Size variants and fixed-column or all-column controls are distinct diagnostics. A rule with too few eligible features records infeasibility instead of silently filling the panel.

## Shared classifier and explanation

Each selected panel is refitted with the same [ridge logistic solver](../src/learner.py). For a logit $f_i=b+x_i^\top\beta$ and a class sign $y_i$ of +1 or −1, it minimizes

$$
\sum_i p_i \log(1+\exp(-y_i f_i))+\frac{0.1}{2}\|\beta\|_2^2.
$$

The intercept is free. T receives half the total weight. The controls divide the remaining half equally by source, then equally within source. Training a panel this way does not estimate population prevalence.

After all fits are sealed, a separate set of 20 generated target rows sets the primary cutoff at its third-smallest logit. The same cutoff applies to both controls. A separate diagnostic uses the second-smallest logit. Test scores enter the pipeline only after calibration is sealed. Mean calls are computed per group first, then averaged within each tissue role. The smaller control specificity is computed last.

A coefficient times a standardized value gives one feature's contribution relative to its training center. The contributions plus the intercept reconstruct the logit. Correlation can redistribute the coefficients, so signs and contributions are model descriptions only.
