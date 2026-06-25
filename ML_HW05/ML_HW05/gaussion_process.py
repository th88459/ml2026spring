import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

def rational_quadratic_kernel(X1, X2, sigma, alpha, length_scale):
    sq_dist = cdist(X1, X2, metric='sqeuclidean')
    K = (sigma**2) * (1 + sq_dist / (2 * alpha * length_scale**2))**(-alpha)
    return K

def gp_predict(X_train, Y_train, X_test, params, beta=5.0):

    sigma, alpha, length_scale = params
    

    K = rational_quadratic_kernel(X_train, X_train, sigma, alpha, length_scale)
    K_star = rational_quadratic_kernel(X_train, X_test, sigma, alpha, length_scale)
    K_star_star = rational_quadratic_kernel(X_test, X_test, sigma, alpha, length_scale)
    

    noise_variance = 1.0 / beta
    K_y = K + noise_variance * np.eye(len(X_train))
    

    K_y_inv = np.linalg.inv(K_y)
    

    mu_star = K_star.T @ K_y_inv @ Y_train
    

    Sigma_star = K_star_star - K_star.T @ K_y_inv @ K_star
    
    return mu_star.flatten(), Sigma_star


def negative_marginal_log_likelihood(params, X_train, Y_train, beta=5.0):

    sigma, alpha, length_scale = params
    
    K = rational_quadratic_kernel(X_train, X_train, sigma, alpha, length_scale)
    K_y = K + (1.0 / beta) * np.eye(len(X_train))
    
    sign, logdet = np.linalg.slogdet(K_y)
    K_y_inv = np.linalg.inv(K_y)
    
    # NMLL = 1/2 * Y^T * K_y^-1 * Y + 1/2 * log|K_y| + N/2 * log(2*pi)
    term1 = 0.5 * Y_train.T @ K_y_inv @ Y_train
    term2 = 0.5 * logdet
    term3 = 0.5 * len(X_train) * np.log(2 * np.pi)
    
    return (term1 + term2 + term3).item()


def plot_gp_on_ax(ax, X_train, Y_train, X_test, mu, Sigma, title):
    """
    將 GP 的結果繪製在指定的座標軸 (ax) 上
    """
    # 畫出 95% 信賴區間 (大約 1.96 個標準差)
    std = np.sqrt(np.diag(Sigma))
    ax.fill_between(X_test.flatten(), mu - 1.96*std, mu + 1.96*std, 
                     color='lightblue', alpha=0.5, label='95% Confidence Interval')
    
    # 畫出預測平均值線
    ax.plot(X_test, mu, 'r-', lw=2, label='Mean of f')
    
    # 畫出訓練資料點
    ax.scatter(X_train, Y_train, c='black', marker='x', label='Training Data')
    
    ax.set_xlim([-60, 60])
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.legend(loc='upper right')
    ax.grid(True)


if __name__ == "__main__":
    data = np.loadtxt('data/input.data')
    X_train = data[:, 0].reshape(-1, 1)
    Y_train = data[:, 1].reshape(-1, 1)
    
    

    X_test = np.linspace(-60, 60, 500).reshape(-1, 1)
    

    initial_params = [1.0, 1.0, 1.0] # [sigma, alpha, length_scale]

    mu_initial, Sigma_initial = gp_predict(X_train, Y_train, X_test, initial_params)

    bounds = ((1e-3, 1e2), (1e-3, 1e2), (1e-3, 1e2))
    res = minimize(negative_marginal_log_likelihood, 
                   initial_params, 
                   args=(X_train, Y_train), 
                   bounds=bounds, 
                   method='L-BFGS-B')
    optimized_params = res.x
    print(f"Optimized Parameters (sigma, alpha, length_scale): {optimized_params}")
    

    mu_opt, Sigma_opt = gp_predict(X_train, Y_train, X_test, optimized_params)
    

    fig, axes = plt.subplots(1, 2, figsize=(16, 6)) 
    

    plot_gp_on_ax(axes[0], X_train, Y_train, X_test, mu_initial, Sigma_initial, "GP Regression (Initial Parameters)")
    plot_gp_on_ax(axes[1], X_train, Y_train, X_test, mu_opt, Sigma_opt, "GP Regression (Optimized Parameters)")

    plt.tight_layout()
    plt.show()