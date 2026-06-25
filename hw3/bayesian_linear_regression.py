import numpy as np
import matplotlib.pyplot as plt
from random_data_generator import generate_polynomial_basis

# ==========================================
# Bayesian Linear Regression
# ==========================================
def get_design_matrix_row(x, n):
    return np.array([[x ** i for i in range(n)]]).T

def bayesian_linear_regression(b, n, a, w):
    """
    Inputs:
        b: precision for initial prior N(0, b^{-1}I)
        n: basis number
        a: variance of the noise (precision beta = 1/a)
        w: weight vector
    """
    beta = 1.0 / a
    
    # Initial prior: w ~ N(m0, S0)
    m0 = np.zeros((n, 1))
    S0 = np.eye(n) / b
    
    prior_m = m0
    prior_S = S0
    
    x_history = []
    y_history = []
    
    # Store parameters for visualization
    history_10 = {}
    history_50 = {}
    
    count = 0
    while True:
        count += 1
        x, y = generate_polynomial_basis(n, a, w)
        x_history.append(x)
        y_history.append(y)
        
        print(f"Add data point ({x:.5f}, {y:.5f}):")
        
        # Design matrix for the current point
        phi = get_design_matrix_row(x, n)
        
        # Compute Posterior
        posterior_S_inv = np.linalg.inv(prior_S) + beta * (phi @ phi.T)
        posterior_S = np.linalg.inv(posterior_S_inv)
        posterior_m = posterior_S @ (np.linalg.inv(prior_S) @ prior_m + beta * y * phi)
        
        print("Posterior mean:")
        for i in range(n):
            print(f"{posterior_m[i, 0]:.10f}")
            
        print("\nPosterior variance:")
        for i in range(n):
            row_str = ", ".join([f"{posterior_S[i, j]:.10f}" for j in range(n)])
            print(row_str)
            
        # Compute Predictive distribution
        predictive_mean = (posterior_m.T @ phi)[0, 0]
        predictive_var = (1.0 / beta) + (phi.T @ posterior_S @ phi)[0, 0]
        
        print(f"\nPredictive distribution ~ N({predictive_mean:.5f}, {predictive_var:.5f})\n")
        print("-" * 50)
        
        # Record snapshots for visualization
        if count == 10:
            history_10 = {'m': posterior_m.copy(), 'S': posterior_S.copy(), 'x': x_history.copy(), 'y': y_history.copy()}
        if count == 50:
            history_50 = {'m': posterior_m.copy(), 'S': posterior_S.copy(), 'x': x_history.copy(), 'y': y_history.copy()}
            
        diff = np.sum(np.abs(prior_m - posterior_m))
        
        prior_m = posterior_m
        prior_S = posterior_S
        
        if count >= 50 and diff < 1e-5:
            break

    # ===============================
    # Visualization
    # ===============================
    def plot_curve(ax, title, posterior_m, posterior_S, x_pts=None, y_pts=None, is_ground_truth=False):
        x_range = np.linspace(-2.0, 2.0, 100)
        mean_curve = []
        var_upper = []
        var_lower = []
        
        for x_val in x_range:
            phi_val = get_design_matrix_row(x_val, n)
            if is_ground_truth:
                # Ground truth: y = W^T * phi(x)
                w_arr = np.array(w).reshape(-1, 1)
                m_val = (w_arr.T @ phi_val)[0, 0]
                v_val = a # Noise variance for ground truth
            else:
                m_val = (posterior_m.T @ phi_val)[0, 0]
                # Variance: distance between red line and mean is ONE variance.
                v_val = a + (phi_val.T @ posterior_S @ phi_val)[0, 0]
            
            mean_curve.append(m_val)
            var_upper.append(m_val + v_val)
            var_lower.append(m_val - v_val)
            
        ax.set_title(title)
        ax.set_xlim([-2.0, 2.0])
        ax.set_ylim([-10.0, 20.0])
        ax.plot(x_range, mean_curve, color='black')
        ax.plot(x_range, var_upper, color='red')
        ax.plot(x_range, var_lower, color='red')
        
        if x_pts is not None and y_pts is not None:
            ax.scatter(x_pts, y_pts, color='steelblue', s=10)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    # 1. Ground truth
    plot_curve(axes[0, 0], "Ground truth", None, None, is_ground_truth=True)
    
    # 2. Final predict result
    plot_curve(axes[0, 1], "Predict result", prior_m, prior_S, x_history, y_history)
    
    # 3. After 10 incomes
    plot_curve(axes[1, 0], "After 10 incomes", history_10['m'], history_10['S'], history_10['x'], history_10['y'])
    
    # 4. After 50 incomes
    plot_curve(axes[1, 1], "After 50 incomes", history_50['m'], history_50['S'], history_50['x'], history_50['y'])
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("\n=== Task 4: Bayesian Linear Regression ===")
    bayesian_linear_regression(b=1, n=3, a=3, w=[1, 2, 3])