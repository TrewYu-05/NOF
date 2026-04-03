import numpy as np
from sklearn.neighbors import KDTree

class NOF:
    def __init__(self):
        self.k = None
        self.NV = None

    def fit_predict(self, X):
        n_samples = X.shape[0]
        tree = KDTree(X)

        # Algorithm 1: NaN-Searching
        r = 1
        Rnb = np.zeros(n_samples, dtype=int)

        # NN_r and RNN_r can be tracked, but wait: NN_r is cumulative?
        # "find the r-th neighbor y for each data point x"
        # Since sklearn KDTree returns sorted neighbors, we can query for up to some max_r.
        # It's better to just query step by step. But KDTree doesn't easily let us query *just* the r-th.
        # We can query all neighbors at once, but we don't know the maximum r.
        # Let's incrementally query if needed, or query a batch.
        batch_size = min(100, n_samples - 1)
        if batch_size == 0:
            batch_size = 1
        current_max_r = batch_size
        distances, indices = tree.query(X, k=min(current_max_r + 1, n_samples)) # +1 because 0-th is the point itself

        prev_zero_count = -1
        unchanged_count = 0

        while True:
            if r > current_max_r:
                current_max_r += batch_size
                current_max_r = min(current_max_r, n_samples - 1)
                distances, indices = tree.query(X, k=current_max_r + 1)

            # The r-th neighbor is at index r (since index 0 is the point itself)
            rth_neighbors = indices[:, r]

            for y in rth_neighbors:
                Rnb[y] += 1

            zero_count = np.sum(Rnb == 0)
            if zero_count == prev_zero_count:
                unchanged_count += 1
            else:
                unchanged_count = 0

            prev_zero_count = zero_count

            if unchanged_count >= 3:
                break

            r += 1

            # safeguard
            if r >= n_samples - 1:
                break

        # The paper says: NV = max(Rnb)
        self.NV = int(np.max(Rnb))
        k = self.NV
        if k == 0:
            k = 1
        if k >= n_samples:
            k = n_samples - 1

        self.k = k

        # compute k-distance and NN_k
        # Query k+1 neighbors to exclude the point itself
        dist_k, ind_k = tree.query(X, k=k + 1)

        # k-distance is the distance to the k-th neighbor
        k_distances = dist_k[:, k]

        # Find all points within k-distance (to form NN_k)
        # Since there could be ties, we use tree.query_radius
        NN_k = tree.query_radius(X, r=k_distances + 1e-9)

        # Remove self from NN_k
        for i in range(n_samples):
            NN_k[i] = NN_k[i][NN_k[i] != i]

        # RNN_k: reverse nearest neighbors
        RNN_k = [[] for _ in range(n_samples)]
        for i in range(n_samples):
            for neighbor in NN_k[i]:
                RNN_k[neighbor].append(i)

        for i in range(n_samples):
            RNN_k[i] = np.array(RNN_k[i], dtype=int)

        # Reachability distance and lrd
        lrd = np.zeros(n_samples)
        for p in range(n_samples):
            if len(NN_k[p]) == 0:
                lrd[p] = 1e-9 # avoid div by zero
                continue

            reach_dist_sum = 0
            for o in NN_k[p]:
                # reach-dist_k(p, o) = max(k-distance(o), d(p, o))
                # d(p, o) is the distance between p and o
                d_p_o = np.linalg.norm(X[p] - X[o])
                reach_dist = max(k_distances[o], d_p_o)
                reach_dist_sum += reach_dist

            if reach_dist_sum == 0:
                lrd[p] = 1e9
            else:
                lrd[p] = len(NN_k[p]) / reach_dist_sum

        # NIS(p) = NN_k(p) U RNN_k(p)
        NIS = [np.union1d(NN_k[p], RNN_k[p]) for p in range(n_samples)]

        # NOF(p)
        nof = np.zeros(n_samples)
        for p in range(n_samples):
            if len(NIS[p]) == 0:
                nof[p] = 0
                continue

            lrd_q_sum = sum(lrd[q] for q in NIS[p])
            nof[p] = lrd_q_sum / (len(NIS[p]) * lrd[p])

        return nof

if __name__ == "__main__":
    np.random.seed(42)
    X = np.random.rand(100, 2)
    nof_algo = NOF()
    scores = nof_algo.fit_predict(X)
    print("NV:", nof_algo.NV)
    print("Top 5 NOF scores:", np.sort(scores)[::-1][:5])
