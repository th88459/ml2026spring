import os
import cv2
import numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import random

def pca_for_lda(X, n_components):

    mean_X = np.mean(X, axis=0)
    X_c = X - mean_X
    S = np.dot(X_c, X_c.T)
    eigenvalues, eigenvectors = np.linalg.eigh(S)
    idx = np.argsort(eigenvalues)[::-1]
    U = np.dot(X_c.T, eigenvectors[:, idx])
    return U[:, :n_components] / np.linalg.norm(U[:, :n_components], axis=0), mean_X

def lda(X, y, n_components):
    n_features = X.shape[1]
    mean_overall = np.mean(X, axis=0)
    S_W = np.zeros((n_features, n_features))
    S_B = np.zeros((n_features, n_features))
    
    for c in np.unique(y):
        X_c = X[y == c]
        mean_c = np.mean(X_c, axis=0)
        diff_W = X_c - mean_c
        S_W += np.dot(diff_W.T, diff_W)
        
        n_c = X_c.shape[0]
        diff_B = (mean_c - mean_overall).reshape(n_features, 1)
        S_B += n_c * np.dot(diff_B, diff_B.T)
    
    A = np.dot(np.linalg.pinv(S_W), S_B)
    eigenvalues, eigenvectors = np.linalg.eig(A)
    eigenvalues, eigenvectors = np.real(eigenvalues), np.real(eigenvectors)
    
    idx = np.argsort(eigenvalues)[::-1]
    return eigenvectors[:, idx][:, :n_components]

def load_images_from_folder(folder_path, target_size=(50, 50)):
    """從指定資料夾讀取影像並回傳特徵矩陣與標籤"""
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
                    img_resized = cv2.resize(img, target_size)
                    X.append(img_resized.flatten())
                    y.append(subject_id)
            except ValueError:
                continue
    return np.array(X), np.array(y)

def plot_faces(W, img_shape=(50, 50), title="Faces"):
    """
    顯示前 25 個特徵臉 (Eigenfaces/Fisherfaces)。
    W: 投影矩陣，每一欄(Column)代表一個特徵臉。
    """
    fig, axes = plt.subplots(5, 5, figsize=(8, 8))
    fig.suptitle(title, fontsize=16)
    for i, ax in enumerate(axes.flatten()):
        # 取出第 i 個主成分並 Reshape 回原本影像大小
        face = W[:, i].reshape(img_shape)
        ax.imshow(face, cmap='gray')
        ax.axis('off')
    plt.tight_layout()
    plt.show()

def plot_reconstruction(X, W, mean_face, img_shape=(50, 50), title="Reconstruction"):
    """
    隨機挑選 10 張影像，展示其原始影像與重建後的影像。
    """
    # 隨機挑選 10 張影像的索引
    indices = random.sample(range(X.shape[0]), 10)
    
    fig, axes = plt.subplots(2, 10, figsize=(15, 3))
    fig.suptitle(title, fontsize=16)
    
    for i, idx in enumerate(indices):
        original_img = X[idx]
        
        # 1. 投影到特徵空間 (降維)
        projected = np.dot(original_img - mean_face, W)
        
        # 2. 從特徵空間重建回影像空間 (還原)
        reconstructed = np.dot(projected, W.T) + mean_face
        
        # 繪製原始影像 (上排)
        axes[0, i].imshow(original_img.reshape(img_shape), cmap='gray')
        axes[0, i].axis('off')
        if i == 0: axes[0, i].set_title("Original")
        
        # 繪製重建影像 (下排)
        axes[1, i].imshow(reconstructed.reshape(img_shape), cmap='gray')
        axes[1, i].axis('off')
        if i == 0: axes[1, i].set_title("Reconstructed")
        
    plt.tight_layout()
    plt.show()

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
        
        print("2. 訓練 LDA (Fisherfaces) 模型...")
        # 步驟 1: PCA 降維至 N-c
        N_minus_c = len(y_train) - len(np.unique(y_train))
        W_pca, mean_face = pca_for_lda(X_train, n_components=N_minus_c)
        X_train_pca = np.dot(X_train - mean_face, W_pca)
        
        # 步驟 2: LDA 降維
        W_lda = lda(X_train_pca, y_train, n_components=25)
        W_fisher = np.dot(W_pca, W_lda)
        
        print("3. 進行降維...")
        X_train_fisher = np.dot(X_train - mean_face, W_fisher)
        X_test_fisher = np.dot(X_test - mean_face, W_fisher)
        
        print("4. 使用 1-NN 進行測試...")
        dists = cdist(X_test_fisher, X_train_fisher, 'euclidean')
        y_pred = y_train[np.argmin(dists, axis=1)]
        acc = np.mean(y_pred == y_test)
        print("5. 顯示前 25 個 Eigenfaces...")
        plot_faces(W_pca, img_shape=(50, 50), title="Top 25 Eigenfaces")

        print("6. 顯示 10 張隨機影像的 PCA 重建結果...")
        plot_reconstruction(X_train, W_pca, mean_face, img_shape=(50, 50), title="LDA Reconstruction (25 components)")
        print(f"LDA (Fisherfaces) 辨識準確率: {acc * 100:.2f}%")