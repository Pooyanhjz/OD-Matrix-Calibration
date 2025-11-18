# odcalib/calibration.py

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from scipy.sparse import csr_matrix

from .assignment import TrafficAssignment


# -----------------------------------
# Helper functions
# -----------------------------------

def _norm_type(x):
    return str(x).strip().lower() if pd.notna(x) else ""


def build_link_maps_from_graph(G):
    r, c = G.nonzero()
    idx_link = list(zip(r.tolist(), c.tolist()))
    link_idx = {pair: k for k, pair in enumerate(idx_link)}
    return link_idx, idx_link


def build_count_lookup(edges_df, node_to_idx):
    cnt = {}
    df = edges_df.copy()
    df["A_Node"] = df["A_Node"].astype(str)
    df["B_Node"] = df["B_Node"].astype(str)
    for _, r in df.iterrows():
        an = r["A_Node"]
        bn = r["B_Node"]
        if (an in node_to_idx) and (bn in node_to_idx):
            i = node_to_idx[an]
            j = node_to_idx[bn]
            c = r.get("count", np.nan)
            cnt[(i, j)] = float(c) if pd.notna(c) else np.nan
    return cnt


def counts_vector_and_weights(idx_link, section_map, count_lookup):
    A = len(idx_link)
    y = np.zeros(A, dtype=float)
    w = np.zeros(A, dtype=float)
    for a, (i, j) in enumerate(idx_link):
        sec = section_map.get((i, j), None)
        c = count_lookup.get((i, j), np.nan)
        if sec is not None:
            w[a] = 1.0
            y[a] = float(c) if np.isfinite(c) else 0.0
        else:
            w[a] = 0.0
            y[a] = 0.0
    return y, w


def build_soft_Pi_from_path_shares(path_shares, od_df, link_idx):
    A = len(link_idx)
    K = len(od_df)
    Pi = np.zeros((A, K), dtype=float)
    for k, rr in od_df.iterrows():
        o = int(rr["_o"])
        d = int(rr["_d"])
        share_dict = path_shares.get((o, d), {})
        for path_tup, share in share_dict.items():
            if share <= 0:
                continue
            for h in range(len(path_tup) - 1):
                a = link_idx.get((path_tup[h], path_tup[h + 1]))
                if a is not None:
                    Pi[a, k] += share
    return Pi


def od_vec_from_df(df):
    return df["demand"].to_numpy(dtype=float)


def update_df_from_vec(df, x_new):
    df2 = df.copy()
    df2["demand"] = x_new
    return df2


def calc_gradient_L2_linearized(
    od_df_current,
    od_df_prior,
    Pi,
    y,
    w,
    gamma,
    use_visible_weights=True,
):
    x = od_vec_from_df(od_df_current)
    x0 = od_vec_from_df(od_df_prior)
    r = Pi @ x - y

    if use_visible_weights:
        links_on_any_path = Pi.sum(axis=1) > 0
        w_eff = w * links_on_any_path
    else:
        w_eff = w

    grad = 2 * gamma * (x - x0) + 2 * (1 - gamma) * (Pi.T @ (w_eff * r))
    return grad


def projected_gradient_step_on_df(od_df_current, grad, eta, eps=0.0):
    x = od_vec_from_df(od_df_current)
    x_new = np.maximum(x - eta * grad, eps)
    return update_df_from_vec(od_df_current, x_new)


# -----------------------------------
# Main ODCalibrator class
# -----------------------------------

class ODCalibrator:
    """
    Single-class OD matrix calibration with DUE assignment.
    """

    def __init__(
        self,
        od_file,
        edges_file,
        time_unit_scale=1.0,
        type_to_capacity=None,
        cap_default=800.0,
        # DUE parameters
        Thr=0.01,
        max_s=200,
        alpha=0.15,
        beta=3.5,
        # OD calibration parameters
        gamma=0.1,
        eta=5e-3,
        inner_steps=20,
        max_outer=20,
        rmse_stop=2.0,
        use_visible_weights=True,
        log_grad_every=5,
        verbose=True,
    ):
        self.od_file = od_file
        self.edges_file = edges_file
        self.time_unit_scale = time_unit_scale
        self.cap_default = cap_default

        self.alpha = alpha
        self.beta = beta
        self.Thr = Thr
        self.max_s = max_s

        self.gamma = gamma
        self.eta = eta
        self.inner_steps = inner_steps
        self.max_outer = max_outer
        self.rmse_stop = rmse_stop
        self.use_visible_weights = use_visible_weights
        self.log_grad_every = log_grad_every
        self.verbose = verbose

        if type_to_capacity is None:
            self.type_to_capacity = {
                "trunk": 1800.0,
                "secondary": 900.0,
                "tertiary": 700.0,
                "tertially": 700.0,
                "residential": 600.0,
            }
        else:
            # shallow copy to avoid surprises
            self.type_to_capacity = dict(type_to_capacity)

        # These will be filled during run()
        self.node_to_idx = None
        self.idx_to_node = None
        self.idx_link = None
        self.link_idx = None
        self.section_map = None
        self.type_map = None
        self.count_lookup = None
        self.y = None
        self.w = None

    # -----------------------------------
    # Public API
    # -----------------------------------
    def run(self, output_dir=".", save_artifacts=True):
        """
        Run the full single-class OD calibration pipeline.

        Parameters
        ----------
        output_dir : str or Path
            Directory where CSV and pickle outputs are saved.
        save_artifacts : bool
            Whether to save the artifacts pickle for QGIS/path export.

        Returns
        -------
        results : dict
            Contains calibrated OD DataFrame, flows, Pi, etc.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # --------------------------
        # Load data
        # --------------------------
        od_df = pd.read_csv(self.od_file, sep=";", decimal=",")
        edges_df = pd.read_csv(self.edges_file)

        edges_df = edges_df.rename(
            columns={
                "oneway": "one_way",
                "A_NODE": "A_Node",
                "B_NODE": "B_Node",
                "sp_lim": "sp_limit",
            }
        )

        required_od_cols = {"origin", "destination", "demand"}
        required_edge_cols = {
            "A_Node",
            "B_Node",
            "distance",
            "one_way",
            "sp_limit",
            "count",
            "section",
            "type",
        }
        if not required_od_cols.issubset(od_df.columns):
            raise ValueError(f"OD file must have columns {required_od_cols}")
        if not required_edge_cols.issubset(edges_df.columns):
            raise ValueError(f"Edges file must have columns {required_edge_cols}")

        # --------------------------
        # Build node index map
        # --------------------------
        nodes = pd.unique(
            pd.concat(
                [
                    edges_df["A_Node"].astype(str),
                    edges_df["B_Node"].astype(str),
                    od_df["origin"].astype(str),
                    od_df["destination"].astype(str),
                ],
                ignore_index=True,
            )
        )
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        idx_to_node = {i: n for n, i in node_to_idx.items()}
        N = len(node_to_idx)

        od_df = od_df.copy()
        od_df["origin"] = od_df["origin"].astype(str)
        od_df["destination"] = od_df["destination"].astype(str)
        od_df["_o"] = od_df["origin"].map(node_to_idx)
        od_df["_d"] = od_df["destination"].map(node_to_idx)
        if od_df[["_o", "_d"]].isna().any().any():
            missing = od_df[od_df[["_o", "_d"]].isna().any(axis=1)]
            raise ValueError(
                "Some OD nodes not in network mapping:\n" + str(missing)
            )

        # --------------------------
        # Build directed graph + capacities
        # --------------------------
        rows, cols, costs = [], [], []
        section_map = {}
        type_map = {}
        cap_map = {}

        edges_df["A_Node"] = edges_df["A_Node"].astype(str)
        edges_df["B_Node"] = edges_df["B_Node"].astype(str)

        orig_pairs = set(zip(edges_df["A_Node"], edges_df["B_Node"]))

        for _, r in edges_df.iterrows():
            a_node = str(r["A_Node"])
            b_node = str(r["B_Node"])
            if a_node not in node_to_idx or b_node not in node_to_idx:
                continue
            a = node_to_idx[a_node]
            b = node_to_idx[b_node]

            dist = float(r["distance"])
            spd = float(r["sp_limit"])
            if not (np.isfinite(dist) and np.isfinite(spd)) or spd <= 0:
                continue
            t = (dist / spd) * self.time_unit_scale
            if not np.isfinite(t) or t <= 0:
                continue

            ow = int(r["one_way"])

            typ = _norm_type(r.get("type", ""))
            cap_val = self.type_to_capacity.get(typ, self.cap_default)

            sec_raw = r.get("section", None)
            sec_val = (
                str(sec_raw).strip()
                if pd.notna(sec_raw) and str(sec_raw).strip() != ""
                else None
            )

            # A->B
            rows.append(a)
            cols.append(b)
            costs.append(t)
            section_map[(a, b)] = sec_val
            type_map[(a, b)] = typ
            cap_map[(a, b)] = cap_val

            # B->A if two-way and not already explicitly present
            if ow == 0 and (b_node, a_node) not in orig_pairs:
                rows.append(b)
                cols.append(a)
                costs.append(t)
                section_map[(b, a)] = (
                    sec_val if sec_val is not None else section_map.get((b, a), None)
                )
                type_map[(b, a)] = typ
                cap_map[(b, a)] = cap_val

        G_base = csr_matrix((costs, (rows, cols)), shape=(N, N))
        link_idx, idx_link = build_link_maps_from_graph(G_base)

        # capacities aligned to idx_link using a map -> more robust
        cap_arr = np.array(
            [cap_map[(i, j)] for (i, j) in idx_link], dtype=float
        )

        # --------------------------
        # Counts and weights
        # --------------------------
        count_lookup = build_count_lookup(edges_df, node_to_idx)
        y, w = counts_vector_and_weights(idx_link, section_map, count_lookup)

        if self.verbose:
            obs_links = int((w > 0).sum())
            print(f"Observed links provided (by section): {obs_links} / {len(idx_link)}")

        # store some things on the instance
        self.node_to_idx = node_to_idx
        self.idx_to_node = idx_to_node
        self.idx_link = idx_link
        self.link_idx = link_idx
        self.section_map = section_map
        self.type_map = type_map
        self.count_lookup = count_lookup
        self.y = y
        self.w = w

        # --------------------------
        # Initial DUE with prior OD
        # --------------------------
        ta = TrafficAssignment(
            G_base, link_idx, cap_arr, alpha=self.alpha, beta=self.beta
        )

        if self.verbose:
            print("Running initial DUE with prior OD list...")

        F_DUE, Gs, iters, last_rel, path_shares = ta.run_DUE(
            od_df, Thr=self.Thr, max_s=self.max_s
        )

        if self.verbose:
            print(
                f"Initial DUE: iterations={iters}, last_rel_error≈{last_rel:.4f}"
            )

        Pi = build_soft_Pi_from_path_shares(path_shares, od_df, link_idx)
        links_on_any_path = Pi.sum(axis=1) > 0
        obs_mask = w > 0
        covered_obs = obs_mask & links_on_any_path

        total_obs = float(y[obs_mask].sum())
        visible_obs = float(y[covered_obs].sum())

        if self.verbose and total_obs > 0:
            print(
                f"Observed links ON any SP path: {int(covered_obs.sum())} / {int(obs_mask.sum())}"
            )
            print(
                f"Observed count mass on visible links: {visible_obs:.1f} / {total_obs:.1f} "
                f"({100.0 * visible_obs / max(total_obs, 1e-9):.1f}%)"
            )

        # --------------------------
        # OD Calibration outer loop
        # --------------------------
        od_prior = od_df.copy()

        for outer in range(self.max_outer):
            # gradient steps with Π fixed
            for t in range(self.inner_steps):
                g = calc_gradient_L2_linearized(
                    od_df,
                    od_prior,
                    Pi,
                    y,
                    w,
                    self.gamma,
                    self.use_visible_weights,
                )
                if (
                    self.verbose
                    and outer == 0
                    and (t % max(1, self.log_grad_every) == 0)
                ):
                    g_norm = float(np.linalg.norm(g, 2))
                    print(
                        f"  [outer {outer + 1}] inner {t:02d}: ||grad||₂ = {g_norm:.3e}"
                    )
                od_df = projected_gradient_step_on_df(
                    od_df, g, self.eta, eps=0.0
                )

            # re-run DUE with updated OD
            F_DUE, Gs, iters, last_rel, path_shares = ta.run_DUE(
                od_df, Thr=self.Thr, max_s=self.max_s
            )

            Pi = build_soft_Pi_from_path_shares(path_shares, od_df, link_idx)

            x = od_vec_from_df(od_df)
            vhat = Pi @ x
            obs_mask = w > 0
            covered_obs = obs_mask & (Pi.sum(axis=1) > 0)

            rmse_all = (
                float(np.sqrt(np.mean((vhat[obs_mask] - y[obs_mask]) ** 2)))
                if np.any(obs_mask)
                else 0.0
            )
            rmse_cov = (
                float(
                    np.sqrt(
                        np.mean((vhat[covered_obs] - y[covered_obs]) ** 2)
                    )
                )
                if np.any(covered_obs)
                else 0.0
            )

            if self.verbose:
                print(
                    f"[outer {outer + 1}/{self.max_outer}] "
                    f"DUE iters={iters}, last_rel≈{last_rel:.4f}, "
                    f"RMSE_all≈{rmse_all:.3f}, RMSE_covered≈{rmse_cov:.3f}"
                )

            if rmse_all < self.rmse_stop:
                if self.verbose:
                    print(
                        f"Early stop: RMSE_all < {self.rmse_stop} at outer iteration {outer + 1}."
                    )
                break

        # --------------------------
        # Save calibrated OD and link flows
        # --------------------------
        od_calibrated = od_df[["origin", "destination", "demand"]].copy()
        od_out_path = output_dir / "calibrated_OD_list.csv"
        od_calibrated.to_csv(od_out_path, index=False)

        rows_out = []
        for a, (i, j) in enumerate(idx_link):
            rows_out.append(
                {
                    "A_Node": idx_to_node[i],
                    "B_Node": idx_to_node[j],
                    "flow": float(F_DUE[a]),
                    "count_used": count_lookup.get((i, j), np.nan),
                    "section": section_map.get((i, j), None),
                    "type": type_map.get((i, j), None),
                    "capacity": float(cap_arr[a]),
                }
            )

        flows_df = pd.DataFrame(rows_out)
        flows_out_path = output_dir / "final_F_DUE_edges.csv"
        flows_df.to_csv(flows_out_path, index=False)

        if self.verbose:
            print(
                f"Saved '{od_out_path.name}' and '{flows_out_path.name}' in '{output_dir.resolve()}'."
            )

        # --------------------------
        # Save artifacts for QGIS export
        # --------------------------
        artifacts = {
            "path_shares": path_shares,
            "idx_link": idx_link,
            "link_idx": link_idx,
            "idx_to_node": idx_to_node,
            "od_df": od_df,  # includes _o, _d
            "section_map": section_map,
        }

        artifacts_path = output_dir / "calibration_artifacts.pkl"
        if save_artifacts:
            with open(artifacts_path, "wb") as f:
                pickle.dump(artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)
            if self.verbose:
                print(
                    f"Saved '{artifacts_path.name}' for the path WKT export step."
                )

        # Store some outputs on the instance and also return them
        self.od_calibrated_ = od_calibrated
        self.F_DUE_ = F_DUE
        self.Pi_ = Pi
        self.Gs_ = Gs

        return {
            "od_calibrated": od_calibrated,
            "F_DUE": F_DUE,
            "Pi": Pi,
            "path_shares": path_shares,
            "idx_link": idx_link,
            "link_idx": link_idx,
            "idx_to_node": idx_to_node,
            "y": y,
            "w": w,
        }
