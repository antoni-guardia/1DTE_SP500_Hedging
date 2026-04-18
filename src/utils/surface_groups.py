from collections import namedtuple
import numpy as np

_SurfaceGroup = namedtuple(
    "SurfaceGroup",
    ["t_val", "r_val", "q_val", "opt_type", "S_g", "K_g", "S_flat", "K_flat", "idx"],
)


def precompute_surface_groups(S, K, T, r, q, option_types):
    """
    Partition the option surface into groups sharing the same (T, r, option_type).

    Must be called once per calibration day, before passing the surface to the
    optimizer.  The result is constant for the entire optimisation and eliminates
    all mask and array-slicing work from the hot objective loop.

    Parameters
    ----------
    S, K, T, r, q : np.ndarray, shape (M,)
    option_types : np.ndarray of str, shape (M,)

    Returns
    -------
    list of _SurfaceGroup
    """
    groups = []
    for t_val in np.unique(T):
        t_mask = T == t_val
        for r_val in np.unique(r[t_mask]):
            tr_mask = t_mask & (r == r_val)
            # q is constant within a (date, exdate) group, hence within (T, r)
            q_val = float(q[tr_mask][0])
            for opt_type in ("call", "put"):
                mask = tr_mask & (option_types == opt_type)
                if not mask.any():
                    continue
                idx = np.where(mask)[0]
                S_flat = S[idx]
                K_flat = K[idx]
                groups.append(
                    _SurfaceGroup(
                        t_val=t_val,
                        r_val=r_val,
                        q_val=q_val,
                        opt_type=opt_type,
                        S_g=S_flat[:, None],  # (M_g, 1) for pricing broadcast
                        K_g=K_flat[:, None],  # (M_g, 1) for pricing broadcast
                        S_flat=S_flat,  # (M_g,) for IV inversion
                        K_flat=K_flat,  # (M_g,) for IV inversion
                        idx=idx,
                    )
                )
    return groups
