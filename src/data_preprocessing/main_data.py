# %%
from src.data_preprocessing.merging_df import merging
from src.data_preprocessing.cleaning import execute_cleaning
from src.data_preprocessing.summary_data import summary_stats
from src.data_preprocessing.surface_creator import (
    create_surfaces_dict,
    create_all_surface_dicts,
)


def main_data_processing():
    merging()
    execute_cleaning()
    summary_stats()
    create_surfaces_dict()
    create_all_surface_dicts()


# %%
if __name__ == "__main__":
    main_data_processing()
