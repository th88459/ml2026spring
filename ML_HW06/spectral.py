import numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import imageio
import cv2
import os
import time

# ==========================================
# 1. 計算 Gram Matrix
# ==========================================
def compute_kernel(image, gamma_s, gamma_c):
    h, w, c = image.shape
    y, x = np.mgrid[0:h, 0:w]
    S = np.column_stack((y.ravel(), x.ravel()))
    C = image.reshape(-1, c)
    
    dist_S = cdist(S, S, metric='sqeuclidean')
    dist_C = cdist(C, C, metric='sqeuclidean')
    
    K = np.exp(-gamma_s * dist_S) * np.exp(-gamma_c * dist_C)
    return K

# ==========================================
# 2. K-means
# ==========================================
def init_centers_euclidean(X, n_clusters, init_method='random'):
    n_samples = X.shape[0]
    
    if init_method == 'random':
        np.random.seed(42)
        indices = np.random.choice(n_samples, n_clusters, replace=False)
        return X[indices].copy()
        
    elif init_method == 'kmeans++':
        np.random.seed(42)
        # 1. 隨機挑選第一個中心點
        first_index = np.random.choice(n_samples)
        centers = [X[first_index]]
        
        # 2. 挑選剩餘的 n_clusters - 1 個中心點
        for _ in range(1, n_clusters):
            # 計算所有點到現有中心點的最短平方距離
            # cdist 會回傳 NxM 矩陣，我們對行(axis=1)取最小值，即為每個點到最近中心的距離平方
            distances_sq = cdist(X, np.array(centers), metric='sqeuclidean')
            min_dist_sq = np.min(distances_sq, axis=1)
            
            # 將距離轉換為機率
            probs = min_dist_sq / np.sum(min_dist_sq)
            
            # 依機率挑選下一個點的索引
            next_index = np.random.choice(n_samples, p=probs)
            centers.append(X[next_index])
            
        return np.array(centers)
        
    else:
        raise ValueError("Unsupported init_method. Use 'random' or 'kmeans++'.")

def standard_kmeans(X, n_clusters, init_method='random', max_iter=100):

    centers = init_centers_euclidean(X, n_clusters, init_method)
    
    history = []
    
    for iteration in range(max_iter):
        # 計算歐式距離平方
        distances = cdist(X, centers, metric='sqeuclidean')
        
        # 重新分派每個點到最近的中心
        assignments = np.argmin(distances, axis=1)
        history.append(assignments.copy())
        
        # 更新中心 (計算群內平均)
        new_centers = np.zeros_like(centers)
        for k in range(n_clusters):
            mask = (assignments == k)
            if np.any(mask): # 確保群內有資料點
                new_centers[k] = X[mask].mean(axis=0)
            else:
                new_centers[k] = centers[k] # 處理空群情況
        
        # 檢查是否收斂 (中心點不再移動)
        if np.allclose(centers, new_centers):
            print(f"K-means converged at iteration {iteration + 1}")
            break
            
        centers = new_centers
        
    return assignments, history

# ==========================================
# 3. Spectral Clustering 演算法核心
# ==========================================
def spectral_clustering(W, n_clusters, cut_type='normalized', init_method='kmeans++'):
    print(f"計算 Degree Matrix (D)...")
    D_diag = np.sum(W, axis=1)
    
    print(f"計算 Laplacian Matrix (L) for {cut_type} cut...")
    if cut_type == 'ratio':
        D = np.diag(D_diag)
        L = D - W
    elif cut_type == 'normalized':
        D_inv_sqrt = np.diag(1.0 / np.sqrt(D_diag + 1e-10))
        I = np.eye(W.shape[0])
        L = I - np.dot(D_inv_sqrt, np.dot(W, D_inv_sqrt))
    else:
        raise ValueError("cut_type must be 'ratio' or 'normalized'")

    print(f"求解特徵值與特徵向量 (Eigen Decomposition)...")
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    
    n_components = max(n_clusters, 3)
    U_full = eigenvectors[:, :n_components]
    
    if cut_type == 'normalized':
        # 對提取出的所有維度進行 L2 正規化
        row_norms = np.linalg.norm(U_full, axis=1, keepdims=True)
        U_full = U_full / (row_norms + 1e-10)
        
    print(f"在 Eigenspace 中執行 K-means (Init: {init_method})...")
    # 注意：K-means 分群必須嚴格遵守只使用前 n_clusters 個維度
    U_kmeans = U_full[:, :n_clusters]
    assignments, history = standard_kmeans(U_kmeans, n_clusters, init_method)
    
    return assignments, history, U_full

# ==========================================
# 4. 高效視覺化
# ==========================================
def save_visualizations(history, image_shape, n_clusters, output_prefix):
    h, w = image_shape[:2]
    cmap = plt.get_cmap("tab10", n_clusters)
    colors = (cmap(np.arange(n_clusters))[:, :3] * 255).astype(np.uint8)
    
    frames = []
    for assign in history:
        frame = colors[assign].reshape((h, w, 3))
        frames.append(frame)
        
    gif_path = f"{output_prefix}.gif"
    imageio.mimsave(gif_path, frames, format='GIF', duration=0.5)
    print(f"GIF saved at: {gif_path}")
    
    png_path = f"{output_prefix}.png"
    last_frame_bgr = frames[-1][..., ::-1] 
    cv2.imwrite(png_path, last_frame_bgr)
    print(f"PNG saved at: {png_path}")
    
# ==========================================
# 5. Eigenspace 視覺化
# ==========================================
def plot_eigenspace(U, assignments, n_clusters, init_method, output_filename="eigenspace.png"):


    fig = plt.figure(figsize=(14, 6))
    cmap = plt.get_cmap("tab10", n_clusters)
    
    scatter_kwargs = {
        'c': assignments,
        'cmap': cmap,
        'alpha': 0.3,
        's': 5,
        'edgecolors': 'none'
    }
    
    ax1 = fig.add_subplot(121)
    scatter1 = ax1.scatter(U[:, 0], U[:, 1], **scatter_kwargs)
    ax1.set_xlabel('Eigenvector 1')
    ax1.set_ylabel('Eigenvector 2')
    ax1.set_title(f'2D Eigenspace Representation')
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    ax2 = fig.add_subplot(122, projection='3d')
    scatter2 = ax2.scatter(U[:, 0], U[:, 1], U[:, 2], **scatter_kwargs)
    ax2.set_xlabel('Eigenvector 1')
    ax2.set_ylabel('Eigenvector 2')
    ax2.set_zlabel('Eigenvector 3')
    ax2.set_title(f'3D Eigenspace Representation')
    
    fig.suptitle(f'Eigenspace Analysis (Initialization: {init_method})', fontsize=16)
    
    cbar = fig.colorbar(scatter1, ax=[ax1, ax2], ticks=range(n_clusters), shrink=0.8)
    cbar.set_label('Cluster Assignment')
    
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Eigenspace plot saved at: {output_filename}")
    plt.close()

if __name__ == "__main__":
    image_path = 'image2.png'
    
    gamma_s = 0.0001
    gamma_c = 1.0       
    n_clusters = 2
    cut_type = 'ratio' # 'ratio' 或 'normalized'
    init_method = 'kmeans++' # 'random' 或 'kmeans++'
    
    os.makedirs("./spectral_clustering_results", exist_ok=True)
    
    file_prefix = f"./spectral_clustering_results/{image_path.split('.')[0]}_{cut_type}_{init_method}_{n_clusters}c"
    
    # 讀取並正規化影像
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    
    start_time = time.time()
    
    print("1. Computing Kernel Matrix (Adjacency Matrix W)...")
    W = compute_kernel(image, gamma_s, gamma_c)
    
    print(f"2. Running Spectral Clustering ({cut_type} cut, Init: {init_method})...")
    final_assignments, history, eigenspace_U = spectral_clustering(W, n_clusters, cut_type, init_method)
    
    print("3. Saving visualizations...")
    save_visualizations(history, image.shape, n_clusters, file_prefix)
    
    print("4. Plotting Eigenspace...")

    eigenspace_plot_path = f"./spectral_clustering_results/{image_path.split('.')[0]}_{cut_type}_eigenspace_{init_method}_{n_clusters}c.png"
    plot_eigenspace(eigenspace_U, final_assignments, n_clusters, init_method, eigenspace_plot_path)
    
    print(f"Total execution time: {time.time() - start_time:.2f} seconds")