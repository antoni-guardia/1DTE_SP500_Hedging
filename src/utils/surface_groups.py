from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SurfaceGroup:
    t_val: float
    r_val: float
    q_val: float
    option_type: str
    S_g: float
    K_g: np.ndarray
    S_flat: np.ndarray
    K_flat: np.ndarray
    idx: np.ndarray


def precompute_surface_groups(S, K, T, r, q, option_types):
    option_types = np.asarray(option_types, dtype=str)
    groups = []

    for t_val in np.unique(T):
        t_mask = T == t_val

        for r_val in np.unique(r[t_mask]):
            tr_mask = t_mask & (r == r_val)

            q_slice = q[tr_mask]
            if not np.allclose(q_slice, q_slice[0]):
                raise ValueError("q not constant within group")

            q_val = float(q_slice[0])

            for opt_type in ("call", "put"):
                mask = tr_mask & (option_types == opt_type)
                if not np.any(mask):
                    continue

                idx = np.where(mask)[0]

                S_flat = S[idx]
                K_flat = K[idx]

                groups.append(
                    SurfaceGroup(
                        t_val=float(t_val),
                        r_val=float(r_val),
                        q_val=q_val,
                        option_type=opt_type,
                        S_g=float(S_flat[0]),
                        K_g=K_flat,
                        S_flat=S_flat,
                        K_flat=K_flat,
                        idx=idx,
                    )
                )

    return groups
