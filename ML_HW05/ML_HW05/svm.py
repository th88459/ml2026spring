import numpy as np
import scipy


aliases_to_patch = [
    'ndarray', 'asarray', 'sparse', 
    'errstate', 'mean', 'sum', 'sqrt', 'corrcoef'
]

for attr in aliases_to_patch:
    if not hasattr(scipy, attr):
        if hasattr(np, attr):
            setattr(scipy, attr, getattr(np, attr))
        elif attr == 'sparse':
            import scipy.sparse as sp
            scipy.sparse = sp

from libsvm.svmutil import *
from scipy.spatial.distance import cdist



def load_data():
    print("Loading data...")
    X_train = np.loadtxt('data/X_train.csv', delimiter=',')
    Y_train = np.loadtxt('data/Y_train.csv', delimiter=',').reshape(-1)
    X_test = np.loadtxt('data/X_test.csv', delimiter=',')
    Y_test = np.loadtxt('data/Y_test.csv', delimiter=',').reshape(-1)
    

    X_train = X_train / 255.0
    X_test = X_test / 255.0
    
    return X_train, Y_train, X_test, Y_test


def part1_compare_kernels(Y_train, X_train, Y_test, X_test):
    print("\n--- Part 1: Kernel Comparison ---")
    
    # -t 0: Linear, -t 1: Polynomial, -t 2: RBF
    # -q: 安靜模式 (不輸出詳細優化過程)
    kernels = {
        "Linear": "-t 0 -q",
        "Polynomial": "-t 1 -q",
        "RBF": "-t 2 -q"
    }
    
    for name, param in kernels.items():
        print(f"\nTraining with {name} Kernel...")
        model = svm_train(Y_train.tolist(), X_train.tolist(), param)
        print(f"Testing {name} Kernel:")
        p_label, p_acc, p_val = svm_predict(Y_test.tolist(), X_test.tolist(), model)



def part2_grid_search(Y_train, X_train):
    print("\n--- Part 2: Grid Search for C-SVC (RBF Kernel) ---")
    C_values = [0.1, 1, 10]
    gamma_values = [0.01, 0.1, 1]
    
    best_acc = 0
    best_params = (None, None)
    
    for c in C_values:
        for g in gamma_values:
            # -t 2 (RBF), -c (Cost), -g (Gamma), -v 5 (5-fold Cross Validation)
            param = f"-t 2 -c {c} -g {g} -v 5 -q"
            print(f"Cross-validation with C={c}, gamma={g}...")
            # 當使用 -v 時，svm_train 會直接回傳 Cross Validation 的準確率數值
            cv_acc = svm_train(Y_train.tolist(), X_train.tolist(), param)
            
            if cv_acc > best_acc:
                best_acc = cv_acc
                best_params = (c, g)
                
    print(f"\nBest Parameters found: C={best_params[0]}, gamma={best_params[1]}")
    print(f"Best Cross-Validation Accuracy: {best_acc}%")
    return best_params


def part3_custom_kernel_test_C(Y_train, X_train, Y_test, X_test, gamma=0.01, C_values=[0.1, 1, 10, 100]):
    print(f"\n--- Part 3: Custom Kernel (Linear + RBF) ---")
    print(f"Using fixed gamma = {gamma}, testing multiple C values...")

    N_train = X_train.shape[0]
    N_test = X_test.shape[0]
    
    # 1. 計算 Linear Kernel: X * X^T
    linear_train = X_train @ X_train.T
    linear_test = X_test @ X_train.T
    
    # 2. 計算 RBF Kernel: exp(-gamma * ||x - y||^2)
    sq_dist_train = cdist(X_train, X_train, 'sqeuclidean')
    rbf_train = np.exp(-gamma * sq_dist_train)
    
    sq_dist_test = cdist(X_test, X_train, 'sqeuclidean')
    rbf_test = np.exp(-gamma * sq_dist_test)
    
    # 3. 組合兩個 Kernel (Linear + RBF)
    K_train_combined = linear_train + rbf_train
    K_test_combined = linear_test + rbf_test
    

    train_idx = np.arange(1, N_train + 1).reshape(-1, 1)
    K_train = np.hstack([train_idx, K_train_combined])
    
    test_idx = np.arange(1, N_test + 1).reshape(-1, 1)
    K_test = np.hstack([test_idx, K_test_combined])
    
    Y_train_list = Y_train.tolist()
    K_train_list = K_train.tolist()
    Y_test_list = Y_test.tolist()
    K_test_list = K_test.tolist()

    for c in C_values:
        print(f"\n>> Training Custom Kernel with C = {c} ...")
        # 動態設定 C 參數: -t 4 代表 Precomputed Kernel, -c 設定懲罰值
        param = f'-t 4 -c {c} -q'
        model = svm_train(Y_train_list, K_train_list, param)
        
        print(f">> Testing Custom Kernel with C = {c}:")
        p_label, p_acc, p_val = svm_predict(Y_test_list, K_test_list, model)


if __name__ == "__main__":
    X_train, Y_train, X_test, Y_test = load_data()
    

    part1_compare_kernels(Y_train, X_train, Y_test, X_test)
    

    best_c, best_g = part2_grid_search(Y_train, X_train)
    
    part3_custom_kernel_test_C(Y_train, X_train, Y_test, X_test, gamma=0.01, C_values=[0.1, 1, 10, 100])