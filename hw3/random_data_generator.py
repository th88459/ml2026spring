import numpy as np
import math

# ==========================================
# 1.a Univariate Gaussian Data Generator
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
# 1.b Polynomial Basis Linear Model Generator
# ==========================================
def generate_polynomial_basis(n, a, w):
    x = np.random.uniform(-1.0, 1.0)
    e = generate_univariate_gaussian(0, a)
    
    y = 0.0
    for i in range(n):
        y += w[i] * (x ** i)
    y += e
    
    return x, y

if __name__ == "__main__":
    print("=== Task 1: random_data_generator ===")
    print("Univariate Gaussian Data Point：",generate_univariate_gaussian(0,1))
    print("Polynomial Basis Linear Model Data Point：",generate_polynomial_basis(4, 1, [1,2,3,4]))