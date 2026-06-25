from random_data_generator import generate_univariate_gaussian

# ==========================================
# Sequential Estimator
# ==========================================
def sequential_estimator(m, s, epsilon=1e-5):
    print(f"Data point source function: N({m}, {s})")
    
    n_points = 0
    est_m = 0.0
    est_s = 0.0
    
    while True:
        x = generate_univariate_gaussian(m, s)
        n_points += 1
        print(f"Add data point: {x}")
        
        prev_m = est_m
        est_m = prev_m + (x - prev_m) / n_points
        
        if n_points == 1:
            est_s_sum = 0.0
        else:
            est_s_sum = est_s * (n_points - 1) + (x - prev_m) * (x - est_m)
            
        est_s = est_s_sum / n_points
        
        print(f"Mean = {est_m} Variance = {est_s}")
        
        if n_points > 1 and abs(est_m - prev_m) < epsilon:
            if abs(est_m - m) < 0.1 and abs(est_s - s) < 0.1: 
                break

if __name__ == "__main__":
    print("=== Task 2: Sequential Estimator ===")
    sequential_estimator(3.0, 5.0)