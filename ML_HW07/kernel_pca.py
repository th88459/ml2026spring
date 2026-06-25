import os
import cv2
import numpy as np
from scipy.spatial.distance import cdist

def compute_kernel(X1, X2, kernel_type='rbf', gamma=0.01, degree=3, coef0=1):
    """計算核矩陣"""
    if kernel_type == 'rbf':
        sq_dists = cdist(X1, X2, 'sqeuclidean')
        return np.exp(-gamma * sq_dists)
    elif kernel_type == 'poly':
        return (gamma * np.dot(X1, X2.T) + coef0) ** degree
    elif kernel_type == 'linear':
        return np.dot(X1, X2.T)

def kernel_pca(X, n_components, kernel_type='rbf', **kwargs):
    K = compute_kernel(X, X, kernel_type, **kwargs)
    N = K.shape[0]
    one_n = np.ones((N, N)) / N
    K_c = K - np.dot(one_n, K) - np.dot(K, one_n) + np.dot(np.dot(one_n, K), one_n)
    
    eigenvalues, eigenvectors = np.linalg.eigh(K_c)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    eigenvalues = eigenvalues[idx]
    
    alphas = eigenvectors[:, :n_components]
    for i in range(alphas.shape[1]):
        # 防止除以零
        alphas[:, i] = alphas[:, i] / np.sqrt(np.abs(eigenvalues[i]) + 1e-15)
    return alphas, X

def load_images_from_folder(folder_path, target_size=(50, 50)):
    X, y = [], []
    if not os.path.exists(folder_path):
        print(f"警告：找不到資料夾 {folder_path}")
        return np.array(X), np.array(y)
        
    for filename in os.listdir(folder_path):
        if filename.startswith("subject"):
            try:
                subject_id = int(filename[7:9])
                img_path = os.path.join(folder_path, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    X.append(cv2.resize(img, target_size).flatten())
                    y.append(subject_id)
            except ValueError:
                continue
    return np.array(X), np.array(y)

if __name__ == '__main__':
    train_dir = "./Yale_Face_Database/Training"
    test_dir = "./Yale_Face_Database/Testing"
    
    print("1. 讀取資料...")
    X_train, y_train = load_images_from_folder(train_dir)
    X_test, y_test = load_images_from_folder(test_dir)
    
    if len(X_train) == 0 or len(X_test) == 0:
        print("讀取失敗，請檢查路徑與檔案結構。")
    else:
        # 影像正規化
        X_train = X_train / 255.0
        X_test = X_test / 255.0
        
        print("2. 訓練 Kernel PCA 模型...")
        # 設定參數 (可根據實驗需求調整 gamma 值)
        gamma_val = 0.05
        alphas, X_train_kpca = kernel_pca(X_train, n_components=25, kernel_type='linear', gamma=gamma_val)
        
        print("3. 進行降維...")
        # 訓練集降維
        K_train = compute_kernel(X_train, X_train, kernel_type='linear', gamma=gamma_val)
        N = K_train.shape[0]
        one_n = np.ones((N, N)) / N
        K_train_c = K_train - np.dot(one_n, K_train) - np.dot(K_train, one_n) + np.dot(np.dot(one_n, K_train), one_n)
        X_train_proj = np.dot(K_train_c, alphas)
        
        # 測試集降維
        K_test = compute_kernel(X_test, X_train, kernel_type='linear', gamma=gamma_val)
        N_test = K_test.shape[0]
        one_n_test = np.ones((N_test, N)) / N
        K_test_c = K_test - np.dot(one_n_test, K_train) - np.dot(K_test, one_n) + np.dot(np.dot(one_n_test, K_train), one_n)
        X_test_proj = np.dot(K_test_c, alphas)
        
        print("4. 使用 1-NN 進行測試...")
        dists = cdist(X_test_proj, X_train_proj, 'euclidean')
        y_pred = y_train[np.argmin(dists, axis=1)]
        acc = np.mean(y_pred == y_test)
        print(f"Kernel PCA 辨識準確率: {acc * 100:.2f}%")