import numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import imageio
import cv2
import os
import time

# ==========================================
# 1. 計算 Gram Matrix (Kernel Matrix)
# ==========================================
def compute_kernel(image, gamma_s, gamma_c):
    """
    計算結合空間與顏色的 Kernel Matrix
    """
    h, w, c = image.shape
    
    # 建立空間座標 S(x) (大小為 10000 x 2)
    y, x = np.mgrid[0:h, 0:w]
    S = np.column_stack((y.ravel(), x.ravel()))
    
    # 提取顏色資訊 C(x) (大小為 10000 x 3)
    C = image.reshape(-1, c)
    
    # 使用 scipy.spatial.distance.cdist 計算 Squared Euclidean Distance
    dist_S = cdist(S, S, metric='sqeuclidean')
    dist_C = cdist(C, C, metric='sqeuclidean')
    
    # 計算最終的 Kernel Matrix
    K = np.exp(-gamma_s * dist_S) * np.exp(-gamma_c * dist_C)
    return K

# ==========================================
# 2. 初始化方法 (支援 Random 與 K-means++)
# ==========================================
def init_clusters(K, n_clusters, init_method='random'):
    n_samples = K.shape[0]
    
    if init_method == 'random':
        np.random.seed(42)
        return np.random.randint(0, n_clusters, n_samples)
        
    elif init_method == 'kmeans++':
        np.random.seed(42)
        # 隨機選擇第一個中心點
        centers = [np.random.randint(0, n_samples)]
        
        for _ in range(1, n_clusters):
            # 尋找每個點到現有中心點的最大相似度 (即最小距離)
            # 在 Kernel 空間中，距離平方 D^2 = 2 - 2*K(x,y)，故 1 - K(x,y) 與距離平方成正比
            max_sim = np.max(K[:, centers], axis=1)
            min_dist_sq = 1.0 - max_sim
            min_dist_sq[min_dist_sq < 0] = 0 # 避免浮點數誤差導致負數
            
            # 計算機率分佈並挑選下一個中心點
            probs = min_dist_sq / np.sum(min_dist_sq)
            next_center = np.random.choice(n_samples, p=probs)
            centers.append(next_center)
            
        # 依據初始中心點進行第一次分派
        assignments = np.argmax(K[:, centers], axis=1)
        return assignments
        

# ==========================================
# 3. Kernel K-means 演算法核心
# ==========================================
def kernel_kmeans(K, n_clusters, init_method='random', max_iter=100):
    n_samples = K.shape[0]
    
    # 初始化
    assignments = init_clusters(K, n_clusters, init_method)
    history = [assignments.copy()]
    
    for iteration in range(max_iter):
        distances = np.zeros((n_samples, n_clusters))
        
        for k in range(n_clusters):
            mask = (assignments == k)
            N_k = np.sum(mask)
            
            if N_k == 0:
                distances[:, k] = np.inf
                continue
            
            # 計算公式項
            term2 = 2.0 * np.sum(K[:, mask], axis=1) / N_k
            term3 = np.sum(K[np.ix_(mask, mask)]) / (N_k ** 2)
            distances[:, k] = 1.0 - term2 + term3
            
        new_assignments = np.argmin(distances, axis=1)
        history.append(new_assignments.copy())
        
        diff = np.sum(new_assignments != assignments)
        print(f"Iteration {iteration + 1}: {diff} points changed clusters.")
        
        if diff == 0:
            print("Converged!")
            break
            
        assignments = new_assignments
        
    return assignments, history

# ==========================================
# 4. 高效視覺化與檔案輸出
# ==========================================
def save_visualizations(history, image_shape, n_clusters, output_prefix):
    h, w = image_shape[:2]
    
    cmap = plt.get_cmap("tab10", n_clusters)
    colors = (cmap(np.arange(n_clusters))[:, :3] * 255).astype(np.uint8)
    
    frames = []
    for assign in history:
        # 直接利用 NumPy 索引替換顏色並改變形狀，不寫入硬碟
        frame = colors[assign].reshape((h, w, 3))
        frames.append(frame)
        
    # 輸出 GIF
    gif_path = f"{output_prefix}.gif"
    imageio.mimsave(gif_path, frames, format='GIF', duration=1)
    print(f"GIF saved at: {gif_path}")
    
    # 輸出最後一幀的 PNG
    png_path = f"{output_prefix}.png"
    last_frame_bgr = frames[-1][..., ::-1] # 透過切片快速轉換 RGB -> BGR
    cv2.imwrite(png_path, last_frame_bgr)
    print(f"PNG saved at: {png_path}")

if __name__ == "__main__":

    image_path = 'image1.png'

    gamma_s = 0.0001
    gamma_c = 1.0       
    n_clusters = 4
   #init_method = 'kmeans++' 
    init_method = 'random'
    
    file_prefix = f"./kernel_kmeans_results/{image_path.split('.')[0]}_{init_method}_{n_clusters}c"
    
    # 使用 OpenCV 讀取圖片，並轉換色彩空間 (BGR -> RGB)
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 執行數值正規化，將 RGB 範圍壓縮至 0.0 ~ 1.0
    image = image.astype(np.float32) / 255.0
    
    start_time = time.time()
    
    print("Computing Kernel Matrix (10000x10000)...")
    K = compute_kernel(image, gamma_s, gamma_c)
    
    print(f"Running Kernel K-means ({init_method}, {n_clusters} clusters)...")
    final_assignments, history = kernel_kmeans(K, n_clusters=n_clusters, init_method=init_method)
    
    print("Saving visualizations...")
    save_visualizations(history, image.shape, n_clusters, file_prefix)
    
    print(f"Total execution time: {time.time() - start_time:.2f} seconds")