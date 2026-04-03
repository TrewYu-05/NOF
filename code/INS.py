import numpy as np
from sklearn.neighbors import KDTree

class INS:
    def __init__(self, k):
        self.k = k

    def fit_predict(self, X):
        n_samples = X.shape[0]

        k = self.k
        if k >= n_samples:
            k = n_samples - 1

        tree = KDTree(X)

        # Query k+1 nearest neighbors (including the point itself)
        distances, indices = tree.query(X, k=k + 1)

        ins_scores = np.zeros(n_samples)

        for p in range(n_samples):
            # Compute centers of gravity for i=1 to k
            # m_i(p) is the centroid of r_i(p), which contains i+1 elements (point itself + i neighbors)
            m_i = np.zeros((k, X.shape[1]))

            for i in range(1, k + 1):
                # indices[p, :i+1] gets the point and its i nearest neighbors
                r_i_indices = indices[p, :i+1]
                m_i[i-1] = np.mean(X[r_i_indices], axis=0)

            # Compute theta_i(p) = distance between m_i(p) and m_{i+1}(p) for i=1 to k-1
            if k > 1:
                theta = np.linalg.norm(m_i[:-1] - m_i[1:], axis=1)

                # Compute delta theta_i(p) = abs(theta_i(p) - theta_{i+1}(p)) for i=1 to k-2
                if k > 2:
                    delta_theta = np.abs(theta[:-1] - theta[1:])
                    ins_scores[p] = np.sum(delta_theta)
                else:
                    # If k=2, the sum of delta_theta is empty according to paper
                    ins_scores[p] = 0
            else:
                ins_scores[p] = 0

        return ins_scores

if __name__ == "__main__":
    np.random.seed(42)
    X = np.random.rand(100, 2)
    ins_algo = INS(k=10)
    scores = ins_algo.fit_predict(X)
    print("Top 5 INS scores:", np.sort(scores)[::-1][:5])
