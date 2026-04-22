from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SurfaceGroup:
    t_val: float
    r_val: float
    option_type: str
    F_flat: np.ndarray
    K_flat: np.ndarray
    idx: np.ndarray


def precompute_surface_groups(F, K, T, r, option_types):
    option_types = np.asarray(option_types, dtype=str)
    groups = []

    for t_val in np.unique(T):
        t_mask = T == t_val

        for r_val in np.unique(r[t_mask]):
            tr_mask = t_mask & (r == r_val)

            for opt_type in ("call", "put"):
                mask = tr_mask & (option_types == opt_type)
                if not np.any(mask):
                    continue

                idx = np.where(mask)[0]

                groups.append(
                    SurfaceGroup(
                        t_val=float(t_val),
                        r_val=float(r_val),
                        option_type=opt_type,
                        F_flat=F[idx],
                        K_flat=K[idx],
                        idx=idx,
                    )
                )

    return groups
