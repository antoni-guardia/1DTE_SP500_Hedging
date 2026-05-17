# Bates Model Pre-Run Predictions

**Date written:** 2026-05-17  
**Author:** Antoni Guardia  
**Status:** PENDING — Bates calibration not yet run

---

## Prediction 1 — κ Upper-Bound Saturation

**Prediction:** Bates Window B κ_ub hit rate < 30%.

**Baseline (Heston, confirmed):**
| Window | DTE | κ_ub hit rate |
|--------|-----|---------------|
| A      | 7   | 74.73%        |
| B      | 30  | **88.78%**    |
| C      | 90  | 55.34%        |

**Mechanism:** In Heston, κ → 20 (upper bound) because κ must absorb the mean-reversion of the variance process AND proxy for fat tails the diffusive SV channel cannot generate. Adding a jump component (Bates = SVJ) should relieve this pressure: the jump term handles the kurtosis/skew separately, leaving κ to describe genuine mean-reversion of V_t. Hence κ should no longer saturate.

**Falsification threshold:** If Bates Win B κ_ub hit rate > 60%, the prediction is falsified.

**Falsification consequences:**

**(a) Structural deficiency — neither model captures it:**  
If κ still saturates in Bates, then kurtosis/skew from jumps is insufficient to relieve the SV channel pressure. There exists a third structural feature of SPX 0DTE surfaces that neither jump intensity, vol-of-vol, nor their combination captures. This is a publishable result: the methodology chapter gets a "model limitations" subsection with a structural decomposition argument.

**(b) Implementation bug — jump term not engaging:**  
If κ saturates and jump parameters (λ_J, μ_J, δ_J) cluster near their lower bounds, the jump component is inactive and Bates reduces to Heston numerically. Diagnose by checking λ_J distribution: if median(λ_J) < 0.20 on Win B days, suspect calibration initialization or bounds issue before drawing conclusion (a).

---

## Prediction 2 — λ_J Collapse Rate (secondary)

**Prediction:** Bates Win B λ_J collapse (λ_J < 0.10) rate ≈ 5–15%.

**Rationale:** Merton Win B collapse rate is 5.2%. Bates has more parameters to trade off against, so collapse may be slightly more frequent (SV absorbs some of the kurtosis, leaving jumps underused on calm days), but the VIX-conditional pattern should mirror Merton: collapse concentrated in low-VIX regime.

**Falsification:** If Bates Win B collapse > 30%, the SV channel is absorbing jump activity systematically, which would explain a high κ_ub hit rate (prediction 1 falsified via mechanism (b)).

---

## What to check after running

1. κ_ub hit rate by window → main prediction
2. λ_J distribution by VIX tercile → secondary prediction + mechanism (b) check
3. RMSE comparison Heston/Merton/Bates by DTE bucket → does Bates dominate on 1DTE?
4. If Bates κ still saturates: plot κ vs λ_J scatter — are they negatively correlated? (would confirm they are substitutes, not complements)
