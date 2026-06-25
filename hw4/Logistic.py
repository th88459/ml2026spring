import numpy as np
import math
import matplotlib.pyplot as plt

# ==========================================
# 1. Univariate Gaussian Data Generator
# ==========================================
def generate_univariate_gaussian(m, s):
    # Box-Muller transform requires uniform(0,1)
    u1 = np.random.uniform(0.0, 1.0)
    u2 = np.random.uniform(0.0, 1.0)
    
    # Standard normal Z ~ N(0, 1)
    z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    
    # Scale and shift to N(m, s)
    return m + math.sqrt(s) * z0

# ==========================================
# 2. Data Generation
# ==========================================
def generate_data(n, mx1, vx1, my1, vy1, mx2, vx2, my2, vy2):
    D1, D2 = [], []
    
    for _ in range(n):
        D1.append([1.0, generate_univariate_gaussian(mx1, vx1), generate_univariate_gaussian(my1, vy1)])
        
    for _ in range(n):
        D2.append([1.0, generate_univariate_gaussian(mx2, vx2), generate_univariate_gaussian(my2, vy2)])
        
    X = np.vstack((D1, D2))
    
    # D1 標籤為 0 (Cluster 1), D2 標籤為 1 (Cluster 2)
    Y = np.hstack((np.zeros(n), np.ones(n)))
    return X, Y

# ==========================================
# 3. Logistic Regression Optimization Functions
# ==========================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -250, 250)))

def gradient_descent(X, Y, lr=0.1, max_iter=10000, tol=1e-4):
    w = np.zeros(X.shape[1])
    for _ in range(max_iter):
        preds = sigmoid(X @ w)
        gradient = X.T @ (preds - Y)
        w_new = w - lr * gradient
        
        if np.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new
    return w

def newtons_method(X, Y, lr=0.1, max_iter=10000, tol=1e-4):
    w = np.zeros(X.shape[1])
    for _ in range(max_iter):
        preds = sigmoid(X @ w)
        gradient = X.T @ (preds - Y)
        
        R = np.diag(preds * (1.0 - preds))
        H = X.T @ R @ X
        
        try:
            if np.linalg.cond(H) > 1 / np.finfo(H.dtype).eps:
                raise np.linalg.LinAlgError
            
            H_inv = np.linalg.inv(H)
            step = H_inv @ gradient
        except np.linalg.LinAlgError:
            # 當 Hessian 為奇異矩陣時，改用最陡下降法 (Steepest descent) 更新 
            step = lr * gradient
            
        w_new = w - step
        
        if np.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new
    return w

# ==========================================
# 4. Evaluation and Visualization
# ==========================================
def print_evaluation(name, w, X, Y):
    print(f"{name}:\n")
    print("w:")
    for weight in w:
        print(f"{weight:.10f}")
    
    preds = sigmoid(X @ w)
    pred_labels = (preds >= 0.5).astype(int)
    
    # Cluster 1 對應 Y=0, Cluster 2 對應 Y=1
    TP_c1 = np.sum((Y == 0) & (pred_labels == 0))
    FN_c1 = np.sum((Y == 0) & (pred_labels == 1))
    FP_c1 = np.sum((Y == 1) & (pred_labels == 0))
    TN_c1 = np.sum((Y == 1) & (pred_labels == 1))
    
    print("\nConfusion Matrix:")
    print(f"{'':<16}{'Predict cluster 1':<20}{'Predict cluster 2'}")
    print(f"{'Is cluster 1':<16}{TP_c1:<20}{FN_c1}")
    print(f"{'Is cluster 2':<16}{FP_c1:<20}{TN_c1}")
    
    sensitivity = TP_c1 / (TP_c1 + FN_c1) if (TP_c1 + FN_c1) > 0 else 0
    specificity = TN_c1 / (FP_c1 + TN_c1) if (FP_c1 + TN_c1) > 0 else 0
    
    print(f"\nSensitivity (Successfully predict cluster 1): {sensitivity:.5f}")
    print(f"Specificity (Successfully predict cluster 2): {specificity:.5f}\n")
    print("-" * 50)
    
    return pred_labels

def plot_results(X, Y, pred_gd, pred_newton):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    
    colors = {0: 'red', 1: 'blue'}
    
    # Plot Ground Truth
    for i in range(len(Y)):
        axs[0].scatter(X[i, 1], X[i, 2], color=colors[Y[i]])
    axs[0].set_title("Ground truth")
    
    # Plot Gradient Descent
    for i in range(len(pred_gd)):
        axs[1].scatter(X[i, 1], X[i, 2], color=colors[pred_gd[i]])
    axs[1].set_title("Gradient descent")
    
    # Plot Newton's Method
    for i in range(len(pred_newton)):
        axs[2].scatter(X[i, 1], X[i, 2], color=colors[pred_newton[i]])
    axs[2].set_title("Newton's method")
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 5. Main Execution
# ==========================================
if __name__ == "__main__":
    n = 50
    mx1, my1 = 1, 1
    mx2, my2 = 3, 3
    vx1, vy1 = 2, 2
    vx2, vy2 = 4, 4
    

    print("Generating data...")
    X, Y = generate_data(n, mx1, vx1, my1, vy1, mx2, vx2, my2, vy2)
    
    w_gd = gradient_descent(X, Y, lr=0.01)
    w_newton = newtons_method(X, Y, lr=0.01)
    
    pred_gd = print_evaluation("Gradient descent", w_gd, X, Y)
    pred_newton = print_evaluation("Newton's method", w_newton, X, Y)
    
    plot_results(X, Y, pred_gd, pred_newton)