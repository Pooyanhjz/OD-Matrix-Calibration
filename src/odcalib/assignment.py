# odcalib/assignment.py

import numpy as np
from collections import defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class TrafficAssignment:
    """
    Handles shortest paths, all-or-nothing (DNL), and DUE with BPR functions.
    """

    def __init__(self, G_base, link_idx, cap_arr, alpha=0.15, beta=3.5):
        """
        Parameters
        ----------
        G_base : csr_matrix
            Base cost matrix (free-flow times).
        link_idx : dict[(i, j) -> int]
            Map from directed link (i, j) to index in flow vector.
        cap_arr : array-like
            Capacity for each link index.
        alpha, beta : float
            BPR parameters.
        """
        self.G_base = G_base.tocsr()
        self.link_idx = link_idx
        self.cap_arr = np.asarray(cap_arr, dtype=float)
        self.alpha = alpha
        self.beta = beta

        self.N = self.G_base.shape[0]
        self.A = len(self.link_idx)

    # --------------------------
    # Shortest paths
    # --------------------------
    def shortest_paths_from_origin(self, graph, orig_idx):
        """
        Compute SP tree from a single origin using Dijkstra.

        Returns
        -------
        paths : list of np.ndarray
            paths[d] is an array of node indices from origin to d.
        """
        paths = [np.array([orig_idx], dtype=int) for _ in range(self.N)]
        _, pred = dijkstra(
            csgraph=graph,
            directed=True,
            indices=orig_idx,
            return_predecessors=True,
        )

        for dest in range(self.N):
            if dest == orig_idx:
                continue
            if pred[dest] in (-9999, -1):
                paths[dest] = np.array([], dtype=int)
                continue
            rev = [dest]
            p = pred[dest]
            while p >= 0:
                rev.append(p)
                p = pred[p]
            paths[dest] = np.array(list(reversed(rev)), dtype=int)
        return paths

    # --------------------------
    # All-or-nothing assignment
    # --------------------------
    def DNL(self, od_df, G_cost):
        """
        Deterministic Network Loading (all-or-nothing) on given cost matrix.

        Parameters
        ----------
        od_df : DataFrame
            Must contain columns '_o', '_d', 'demand'.
        G_cost : csr_matrix
            Cost matrix to use for shortest paths.

        Returns
        -------
        F : np.ndarray
            Link flows (length A).
        """
        F = np.zeros(self.A, dtype=float)
        unique_O = od_df["_o"].unique()
        sp_cache = {
            o: self.shortest_paths_from_origin(G_cost, int(o)) for o in unique_O
        }

        for _, r in od_df.iterrows():
            o = int(r["_o"])
            d = int(r["_d"])
            q = float(r["demand"])
            if q <= 0:
                continue
            path = sp_cache[o][d]
            if len(path) < 2:
                continue
            for h in range(len(path) - 1):
                a = self.link_idx.get((int(path[h]), int(path[h + 1])))
                if a is not None:
                    F[a] += q
        return F

    # --------------------------
    # DUE with BPR
    # --------------------------
    def run_DUE(self, od_df, Thr=0.01, max_s=200):
        """
        Perform a simple MSA-based DUE with BPR link performance functions.

        Parameters
        ----------
        od_df : DataFrame
            Must contain '_o', '_d', 'demand'.
        Thr : float
            Relative change threshold.
        max_s : int
            Maximum MSA iterations.

        Returns
        -------
        F_DUE : np.ndarray
            Equilibrium link flows.
        Gs : csr_matrix
            Final cost matrix.
        iters : int
            Number of iterations performed.
        last_rel : float
            Final relative change.
        path_shares : dict[(o,d) -> {path_tup: share}]
            Path share estimates for each OD pair.
        """
        F_DUE = np.zeros(self.A, dtype=float)
        e = [5.0, 5.0]
        s = 1
        Gs = self.G_base.copy().tocsr()

        path_shares = defaultdict(dict)

        while (s < 20) or (e[-1] > Thr):
            # update costs using BPR on current flows
            r, c = self.G_base.nonzero()
            data = self.G_base.data.copy()
            for idx, (ri, ci) in enumerate(zip(r, c)):
                a = self.link_idx[(ri, ci)]
                flow = F_DUE[a]
                cap_a = max(self.cap_arr[a], 1e-9)
                data[idx] = data[idx] * (1.0 + self.alpha * (flow / cap_a) ** self.beta)
            Gs = csr_matrix((data, (r, c)), shape=self.G_base.shape)

            # AON on updated costs + path shares (MSA)
            F_sample = np.zeros(self.A, dtype=float)
            unique_O = od_df["_o"].unique()
            sp_cache = {
                o: self.shortest_paths_from_origin(Gs, int(o)) for o in unique_O
            }

            for _, rr in od_df.iterrows():
                o = int(rr["_o"])
                d = int(rr["_d"])
                q = float(rr["demand"])
                if q <= 0:
                    continue
                path = sp_cache[o][d]
                if len(path) < 2:
                    continue

                # flows
                for h in range(len(path) - 1):
                    a = self.link_idx.get((int(path[h]), int(path[h + 1])))
                    if a is not None:
                        F_sample[a] += q

                # path shares via MSA
                key = (o, d)
                if key in path_shares:
                    for pth in list(path_shares[key].keys()):
                        path_shares[key][pth] *= (s - 1.0) / s
                else:
                    path_shares[key] = {}
                tup = tuple(map(int, path))
                path_shares[key][tup] = path_shares[key].get(tup, 0.0) + 1.0 / s

            tmp = F_DUE.copy()
            F_DUE = ((s - 1) * F_DUE + F_sample) / float(s)

            num = np.linalg.norm(F_DUE - tmp, 1)
            den = np.linalg.norm(tmp, 1) + 1e-12
            e.append(num / den)

            s += 1
            if s > max_s:
                break

        # normalize per-OD shares to sum 1
        for key, dct in path_shares.items():
            tot = sum(dct.values())
            if tot > 0:
                for pth in dct:
                    dct[pth] /= tot

        return F_DUE, Gs, s - 1, e[-1], path_shares
