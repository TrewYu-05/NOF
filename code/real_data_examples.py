import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine, load_iris
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from NOF import NOF
from INS import INS

def compute_metrics(scores, true_outlier_indices):
    """
    Computes Accuracy (Acc) and Rank-Power (RP).
    scores: higher means more outlier
    true_outlier_indices: indices of the actual outliers
    """
    n_outliers = len(true_outlier_indices)

    # Sort indices by score descending
    ranked_indices = np.argsort(scores)[::-1]

    # Find how many true outliers are in the top n_outliers
    top_n_indices = ranked_indices[:n_outliers]
    acc = len(set(top_n_indices).intersection(set(true_outlier_indices))) / n_outliers

    # Calculate RP
    # Find rank of each true outlier (1-based index)
    rank_sum = 0
    for idx in true_outlier_indices:
        rank = np.where(ranked_indices == idx)[0][0] + 1
        rank_sum += rank

    rp = (n_outliers * (n_outliers + 1) / 2) / rank_sum

    return acc, rp

def run_experiment(dataset_name, X, y, target_outlier_class, num_outliers=6):
    print(f"Running experiment for {dataset_name}...")

    # Filter dataset
    # Keep two classes as normal, extract num_outliers from the target class
    normal_classes = [c for c in np.unique(y) if c != target_outlier_class]

    X_normal = X[np.isin(y, normal_classes)]
    y_normal = y[np.isin(y, normal_classes)]

    X_outlier_full = X[y == target_outlier_class]

    # Randomly select num_outliers
    np.random.seed(42) # For reproducibility
    indices = np.random.choice(len(X_outlier_full), num_outliers, replace=False)
    X_outlier = X_outlier_full[indices]

    # Combine
    X_exp = np.vstack((X_normal, X_outlier))
    true_outlier_indices = list(range(len(X_normal), len(X_exp)))

    results = []

    # 1. NOF
    nof = NOF()
    nof_scores = nof.fit_predict(X_exp)
    NV = nof.NV
    acc, rp = compute_metrics(nof_scores, true_outlier_indices)
    results.append({
        'Dataset': dataset_name,
        'Method': 'NOF',
        'K': NV,
        'NV': NV,
        'Acc': acc,
        'RP': rp
    })

    nof_top_n = np.argsort(nof_scores)[::-1][:num_outliers]

    # Define K values to test for LOF and INS
    # The paper tests K=10, 20, 50 for Wine, and K=7, 15, 50 for Iris
    if dataset_name == 'Wine':
        k_values = [10, 20, 50, NV]
    else:
        k_values = [7, 15, 50, NV]

    # unique k_values
    k_values = sorted(list(set(k_values)))

    for k in k_values:
        # LOF
        # scikit-learn LOF score_samples returns negative outlier factor (higher means more normal)
        # We need positive outlier factor (higher means more outlier), so we multiply by -1
        lof = LocalOutlierFactor(n_neighbors=min(k, len(X_exp)-1), novelty=False)
        lof.fit(X_exp)
        lof_scores = -lof.negative_outlier_factor_
        acc, rp = compute_metrics(lof_scores, true_outlier_indices)
        results.append({
            'Dataset': dataset_name,
            'Method': 'LOF',
            'K': k,
            'NV': NV,
            'Acc': acc,
            'RP': rp
        })

        # INS
        ins = INS(k=k)
        ins_scores = ins.fit_predict(X_exp)
        acc, rp = compute_metrics(ins_scores, true_outlier_indices)
        results.append({
            'Dataset': dataset_name,
            'Method': 'INS',
            'K': k,
            'NV': NV,
            'Acc': acc,
            'RP': rp
        })

    # PCA visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_exp)

    return results, X_pca, true_outlier_indices, nof_top_n

def main():
    os.makedirs('results', exist_ok=True)
    all_results = []

    # Wine dataset
    wine = load_wine()
    # Let's say class 0 is outlier class. We can make it a variable.
    target_outlier_class_wine = 0
    res_wine, X_pca_wine, true_idx_wine, nof_top_idx_wine = run_experiment('Wine', wine.data, wine.target, target_outlier_class_wine)
    all_results.extend(res_wine)

    # Iris dataset
    iris = load_iris()
    target_outlier_class_iris = 0
    res_iris, X_pca_iris, true_idx_iris, nof_top_idx_iris = run_experiment('Iris', iris.data, iris.target, target_outlier_class_iris)
    all_results.extend(res_iris)

    # Save results
    df = pd.DataFrame(all_results)

    # Sort for better readability
    df = df.sort_values(by=['Dataset', 'Method', 'K'])
    df.to_csv('results/real_data.csv', index=False)
    print("\nResults saved to results/real_data.csv")
    print(df.to_string(index=False))

    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot Wine
    ax = axes[0]
    ax.scatter(X_pca_wine[:, 0], X_pca_wine[:, 1], c='blue', label='Normal', alpha=0.5, s=20)
    ax.scatter(X_pca_wine[true_idx_wine, 0], X_pca_wine[true_idx_wine, 1], c='red', label='True Outliers', marker='s', s=40)
    ax.scatter(X_pca_wine[nof_top_idx_wine, 0], X_pca_wine[nof_top_idx_wine, 1], facecolors='none', edgecolors='black', s=80, label='NOF Detected')
    ax.set_title('Wine PCA')
    ax.legend()

    # Plot Iris
    ax = axes[1]
    ax.scatter(X_pca_iris[:, 0], X_pca_iris[:, 1], c='blue', label='Normal', alpha=0.5, s=20)
    ax.scatter(X_pca_iris[true_idx_iris, 0], X_pca_iris[true_idx_iris, 1], c='red', label='True Outliers', marker='s', s=40)
    ax.scatter(X_pca_iris[nof_top_idx_iris, 0], X_pca_iris[nof_top_idx_iris, 1], facecolors='none', edgecolors='black', s=80, label='NOF Detected')
    ax.set_title('Iris PCA')
    ax.legend()

    plt.tight_layout()
    plt.savefig('results/pca_visualization.png')
    print("Visualization saved to results/pca_visualization.png")

if __name__ == "__main__":
    main()
