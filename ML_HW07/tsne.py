#
#  tsne.py (Modified for ML Homework 7)
#

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os

def Hbeta(D=np.array([]), beta=1.0):
    P = np.exp(-D.copy() * beta)
    sumP = sum(P)
    H = np.log(sumP) + beta * np.sum(D * P) / sumP
    P = P / sumP
    return H, P

def x2p(X=np.array([]), tol=1e-5, perplexity=30.0):
    print("Computing pairwise distances...")
    (n, d) = X.shape
    sum_X = np.sum(np.square(X), 1)
    D = np.add(np.add(-2 * np.dot(X, X.T), sum_X).T, sum_X)
    P = np.zeros((n, n))
    beta = np.ones((n, 1))
    logU = np.log(perplexity)

    for i in range(n):
        if i % 500 == 0:
            print("Computing P-values for point %d of %d..." % (i, n))
        betamin = -np.inf
        betamax = np.inf
        Di = D[i, np.concatenate((np.r_[0:i], np.r_[i+1:n]))]
        (H, thisP) = Hbeta(Di, beta[i])

        Hdiff = H - logU
        tries = 0
        while np.abs(Hdiff) > tol and tries < 50:
            if Hdiff > 0:
                betamin = beta[i].copy()
                if betamax == np.inf or betamax == -np.inf:
                    beta[i] = beta[i] * 2.
                else:
                    beta[i] = (beta[i] + betamax) / 2.
            else:
                betamax = beta[i].copy()
                if betamin == np.inf or betamin == -np.inf:
                    beta[i] = beta[i] / 2.
                else:
                    beta[i] = (beta[i] + betamin) / 2.
            (H, thisP) = Hbeta(Di, beta[i])
            Hdiff = H - logU
            tries += 1
        P[i, np.concatenate((np.r_[0:i], np.r_[i+1:n]))] = thisP

    print("Mean value of sigma: %f" % np.mean(np.sqrt(1 / beta)))
    return P

def pca(X=np.array([]), no_dims=50):
    print("Preprocessing the data using PCA...")
    (n, d) = X.shape
    X = X - np.tile(np.mean(X, 0), (n, 1))
    (l, M) = np.linalg.eig(np.dot(X.T, X))
    Y = np.dot(X, M[:, 0:no_dims])
    return Y

def tsne(X=np.array([]), no_dims=2, initial_dims=50, perplexity=30.0, symmetric_sne=False):
    """
    執行 t-SNE 或 Symmetric SNE
    新增參數: symmetric_sne (預設為 False)
    回傳: Y (最終降維結果), Y_history (歷史軌跡), P (高維相似度), Q (低維相似度)
    """
    if isinstance(no_dims, float):
        print("Error: array X should have type float.")
        return -1
    if round(no_dims) != no_dims:
        print("Error: number of dimensions should be an integer.")
        return -1

    X = pca(X, initial_dims).real
    (n, d) = X.shape
    max_iter = 1000
    initial_momentum = 0.5
    final_momentum = 0.8
    eta = 500
    min_gain = 0.01
    Y = np.random.randn(n, no_dims)
    dY = np.zeros((n, no_dims))
    iY = np.zeros((n, no_dims))
    gains = np.ones((n, no_dims))

    P = x2p(X, 1e-5, perplexity)
    P = P + np.transpose(P)
    P = P / np.sum(P)
    P = P * 4.									
    P = np.maximum(P, 1e-12)

    Y_history = []

    for iter in range(max_iter):
        sum_Y = np.sum(np.square(Y), 1)
        distances = np.add(np.add(-2. * np.dot(Y, Y.T), sum_Y).T, sum_Y)
        
        # 根據是否為 Symmetric SNE 計算 Q 分佈
        if symmetric_sne:
            num = np.exp(-distances)
        else:
            num = 1. / (1. + distances)
            
        num[range(n), range(n)] = 0.
        Q = num / np.sum(num)
        Q = np.maximum(Q, 1e-12)

        # 根據是否為 Symmetric SNE 計算梯度
        PQ = P - Q
        for i in range(n):
            if symmetric_sne:
                dY[i, :] = np.sum(np.tile(PQ[:, i], (no_dims, 1)).T * (Y[i, :] - Y), 0)
            else:
                dY[i, :] = np.sum(np.tile(PQ[:, i] * num[:, i], (no_dims, 1)).T * (Y[i, :] - Y), 0)

        if iter < 20:
            momentum = initial_momentum
        else:
            momentum = final_momentum
            
        gains = (gains + 0.2) * ((dY > 0.) != (iY > 0.)) + \
                (gains * 0.8) * ((dY > 0.) == (iY > 0.))
        gains[gains < min_gain] = min_gain
        iY = momentum * iY - eta * (gains * dY)
        Y = Y + iY
        Y = Y - np.tile(np.mean(Y, 0), (n, 1))

        if (iter + 1) % 50 == 0:
            C = np.sum(P * np.log(P / Q))
            print("Iteration %d: error is %f" % (iter + 1, C))

        if iter == 100:
            P = P / 4.

        # 紀錄優化過程
        if iter % 20 == 0:
            Y_history.append(Y.copy())

    return Y, Y_history, P, Q


# ================= 工具函式 =================

def save_animation(Y_history, labels, filename, title="Optimization"):
    print(f"Saving animation to {filename}...")
    fig, ax = plt.subplots(figsize=(8, 8))
    scatter = ax.scatter(Y_history[0][:, 0], Y_history[0][:, 1], c=labels, cmap='tab10', s=15, alpha=0.8)
    
    all_y = np.vstack(Y_history)
    min_b, max_b = all_y.min() - 5, all_y.max() + 5
    ax.set_xlim(min_b, max_b)
    ax.set_ylim(min_b, max_b)
    
    def update(frame):
        scatter.set_offsets(Y_history[frame])
        ax.set_title(f"{title} - Iteration: {frame * 20}")
        return scatter,

    anim = animation.FuncAnimation(fig, update, frames=len(Y_history), interval=100)
    anim.save(filename, writer='pillow')
    plt.close(fig)

def plot_similarity_distributions(P, Q, title_prefix):
    p_flat = P.flatten()
    q_flat = Q.flatten()
    p_flat = p_flat[p_flat > 1e-10]
    q_flat = q_flat[q_flat > 1e-10]
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(p_flat, bins=50, color='blue', alpha=0.7, log=True)
    plt.title(f"{title_prefix}: High-D (P)")
    plt.xlabel("Similarity Value")
    plt.ylabel("Frequency (Log Scale)")
    
    plt.subplot(1, 2, 2)
    plt.hist(q_flat, bins=50, color='red', alpha=0.7, log=True)
    plt.title(f"{title_prefix}: Low-D (Q)")
    plt.xlabel("Similarity Value")
    
    plt.tight_layout()
    plt.savefig(f"{title_prefix.replace(' ', '_')}_Dist.png")
    plt.close()

def plot_scatter(Y, labels, title, filename):
    plt.figure(figsize=(8, 8))
    plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap='tab10', s=15, alpha=0.8)
    plt.title(title)
    plt.colorbar(ticks=range(10))
    plt.savefig(filename)
    plt.close()

# ================= 執行區塊 =================

if __name__ == "__main__":
    if not os.path.exists("tsne_python/mnist2500_X.txt") or not os.path.exists("mnist2500_labels.txt"):
        print("Error: Missing mnist2500_X.txt or mnist2500_labels.txt")
        exit()

    print("Loading data...")
    X = np.loadtxt("tsne_python/mnist2500_X.txt")
    labels = np.loadtxt("tsne_python/mnist2500_labels.txt")
    
    # ----------------------------------------------------
    # Part 2 & 3: t-SNE vs Symmetric SNE
    # ----------------------------------------------------
    print("\n[Running Symmetric SNE...]")
    Y_ssne, hist_ssne, P_ssne, Q_ssne = tsne(X, perplexity=30.0, symmetric_sne=True)
    save_animation(hist_ssne, labels, "ssne_optimization.gif", "Symmetric SNE")
    plot_similarity_distributions(P_ssne, Q_ssne, "Symmetric SNE")
    plot_scatter(Y_ssne, labels, "Symmetric SNE Final", "ssne_final.png")
    
    print("\n[Running t-SNE...]")
    Y_tsne, hist_tsne, P_tsne, Q_tsne = tsne(X, perplexity=30.0, symmetric_sne=False)
    save_animation(hist_tsne, labels, "tsne_optimization.gif", "t-SNE")
    plot_similarity_distributions(P_tsne, Q_tsne, "t-SNE")
    plot_scatter(Y_tsne, labels, "t-SNE Final", "tsne_final.png")
    
    # ----------------------------------------------------
    # Part 4: Perplexity 測試
    # ----------------------------------------------------
    print("\n[Testing Perplexities for t-SNE...]")
    perplexities = [5, 50, 100]
    
    for perp in perplexities:
        print(f"\nRunning t-SNE (Perplexity = {perp})...")
        Y_perp, _, _, _ = tsne(X, perplexity=perp, symmetric_sne=False)
        plot_scatter(Y_perp, labels, f"t-SNE (Perplexity={perp})", f"tsne_perp_{perp}.png")
        
    print("\nExecution Complete. All files saved to the current directory.")