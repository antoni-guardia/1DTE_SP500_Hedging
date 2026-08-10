# %%
from src.results.model_fitting import fit_summary_all, fit_summary_1dte
from src.results.factorial_decomposition import (
    factorial_contributions,
    factorial_windows,
)
from src.results.horse_race import (
    full_horse_race,
    pairwise_dm_tests,
    holm_pairwise_matrix,
)
from src.results.conditional_performance import (
    delta_gamma_horse_race,
    portfolio_mahe,
    mahe_heatmap,
)


def main_results():
    fit_summary_all()
    fit_summary_1dte()
    factorial_contributions()
    factorial_windows()
    full_horse_race()
    pairwise_dm_tests()
    holm_pairwise_matrix()
    delta_gamma_horse_race()
    portfolio_mahe()
    mahe_heatmap()


# %%
if __name__ == "__main__":
    main_results()
