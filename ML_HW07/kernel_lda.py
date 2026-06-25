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

def kernel_lda(X, y, n_components, kernel_type='rbf', **kwargs):
    K = compute_kernel(X, X, kernel_type, **kwargs)
    N = K.shape[0]
    class_labels = np.unique(y)
    
    M = np.zeros((N, N))
    N_mat = np.zeros((N, N))
    M_star = np.mean(K, axis=1, keepdims=True)
    
    for c in class_labels:
        idx = np.where(y == c)[0]
        n_c = len(idx)
        K_c = K[:, idx]
        I_c = np.eye(n_c)
        one_c = np.ones((n_c, n_c)) / n_c
        N_mat += np.dot(np.dot(K_c, (I_c - one_c)), K_c.T)
        
        M_c = np.mean(K_c, axis=1, keepdims=True)
        diff = M_c - M_star
        M += n_c * np.dot(diff, diff.T)
    
    epsilon = 1e-5
    N_mat += np.eye(N) * epsilon
    A = np.dot(np.linalg.pinv(N_mat), M)
    eigenvalues, eigenvectors = np.linalg.eig(A)
    
    eigenvalues, eigenvectors = np.real(eigenvalues), np.real(eigenvectors)
    idx = np.argsort(eigenvalues)[::-1]
    alphas = eigenvectors[:, idx][:, :n_components]
    
    for i in range(alphas.shape[1]):
        alphas[:, i] = alphas[:, i] / np.linalg.norm(alphas[:, i])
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
        
        print("2. 訓練 Kernel LDA 模型...")
        # 嘗試使用 Polynomial kernel
        gamma_val = 1.0
        degree_val = 2
        alphas, X_train_klda = kernel_lda(X_train, y_train, n_components=25, kernel_type='linear', gamma=gamma_val, degree=degree_val)
        
        print("3. 進行降維...")
        K_train = compute_kernel(X_train, X_train, kernel_type='linear', gamma=gamma_val, degree=degree_val)
        X_train_proj = np.dot(K_train, alphas)
        
        K_test = compute_kernel(X_test, X_train, kernel_type='linear', gamma=gamma_val, degree=degree_val)
        X_test_proj = np.dot(K_test, alphas)
        
        print("4. 使用 1-NN 進行測試...")
        dists = cdist(X_test_proj, X_train_proj, 'euclidean')
        y_pred = y_train[np.argmin(dists, axis=1)]
        acc = np.mean(y_pred == y_test)
        print(f"Kernel LDA 辨識準確率: {acc * 100:.2f}%")