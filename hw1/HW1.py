import sys
import matplotlib.pyplot as plt
import numpy as np  

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def matmul(A, B):
    result = [[0.0 for _ in range(len(B[0]))] for _ in range(len(A))]
    for i in range(len(A)):
        for j in range(len(B[0])):
            for k in range(len(B)):
                result[i][j] += A[i][k] * B[k][j]
    return result

def get_identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def gauss_jordan_inverse(M):
    n = len(M)
    aug = [row[:] + I_row[:] for row, I_row in zip(M, get_identity(n))]
    
    for i in range(n):       
        max_row = i
        for k in range(i + 1, n):
            if abs(aug[k][i]) > abs(aug[max_row][i]):
                max_row = k
        if aug[max_row][i] == 0:
            raise ValueError("矩陣不可逆")
        if max_row!=i:
            aug[i],aug[max_row]=aug[max_row],aug[i]
        pivot = aug[i][i]
        for j in range(2 * n):
            aug[i][j] /= pivot
            
        for k in range(n):
            if k != i:
                factor = aug[k][i]
                for j in range(2 * n):
                    aug[k][j] -= factor * aug[i][j]
                    
    return [row[n:] for row in aug]


def read_data(filepath):
    x_data, y_data = [], []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                x, y = line.strip().split(',')
                x_data.append(float(x))
                y_data.append(float(y))
    return x_data, y_data


def closed_form_lse(x_data, y_data, n_bases, lambda_val):
    A = []
    for x in x_data:
        row = [x**i for i in range(n_bases - 1, -1, -1)] 
        A.append(row)
        
    y = [[val] for val in y_data]
    
    A_T = transpose(A)
    A_T_A = matmul(A_T, A)
    
    for i in range(n_bases):
        A_T_A[i][i] += lambda_val
        
    inverse_matrix = gauss_jordan_inverse(A_T_A)
    w = matmul(matmul(inverse_matrix, A_T), y)
    
    return [val[0] for val in w]


def calculate_error(x_data, y_data, weights):
    total_error = 0.0
    n_bases = len(weights)
    for x, y_true in zip(x_data, y_data):
        y_pred = sum(weights[i] * (x**(n_bases - 1 - i)) for i in range(n_bases))
        total_error += (y_pred - y_true) ** 2
    return total_error

def print_result(method_name, weights, error):
    print(f"{method_name}:")
    
    terms = []
    n_bases = len(weights)
    for i, w in enumerate(weights):
        power = n_bases - 1 - i
        if power > 0:
            terms.append(f"{w} x^{power}" if power > 1 else f"{w} x")
        else:
            terms.append(f"{w}")
            
    equation = " + ".join(terms).replace("+ -", "- ")
    print(f"Fitting line: {equation}")
    print(f"Total error: {error}\n")

def sign(x):
    if x > 0:
        return 1.0
    elif x < 0:
        return -1.0
    else:
        return 0.0

def steepest_descent(x_data, y_data, n_bases, lambda_val, learning_rate=1e-7, iterations=500000):
    A = []
    for x in x_data:
        row = [x**i for i in range(n_bases - 1, -1, -1)]
        A.append(row)
    y = [[val] for val in y_data]

    A_T = transpose(A)
    A_T_A = matmul(A_T, A)
    A_T_y = matmul(A_T, y)

    w = [[0.0] for _ in range(n_bases)]

    for _ in range(iterations):
        ATAw = matmul(A_T_A, w)
        for i in range(n_bases):
            #(A^T * A * w) - 2 * (A^T * y) + lambda * sign(w)
            grad = 2 * (ATAw[i][0] - A_T_y[i][0]) + lambda_val * sign(w[i][0])
            w[i][0] -= learning_rate * grad
    return [val[0] for val in w]

def newtons_method(x_data, y_data, n_bases, iterations=1):
    A = []
    for x in x_data:
        row = [x**i for i in range(n_bases - 1, -1, -1)]
        A.append(row)
    y = [[val] for val in y_data]

    A_T = transpose(A)
    A_T_A = matmul(A_T, A)
    A_T_y = matmul(A_T, y)

    #H = 2 * A^T * A
    H = [[2 * val for val in row] for row in A_T_A]
    H_inv = gauss_jordan_inverse(H)

    w = [[0.0] for _ in range(n_bases)]

    for _ in range(iterations):
        #gradient = 2 * A^T * A * w - 2 * A^T * y
        ATAw = matmul(A_T_A, w)
        grad = [[2 * ATAw[i][0] - 2 * A_T_y[i][0]] for i in range(n_bases)]

        # step = H^-1 * grad
        step = matmul(H_inv, grad)

        #w_new = w_old - step
        for i in range(n_bases):
            w[i][0] -= step[i][0]
    return [val[0] for val in w]

def plot_all_results(x_data, y_data, results_list):
    num_plots = len(results_list)
    

    fig, axes = plt.subplots(num_plots, 1, figsize=(8, 4 * num_plots))
    

    x_min, x_max = min(x_data), max(x_data)
    x_curve = np.linspace(x_min - 1, x_max + 1, 100) 
    

    for i, (method_name, weights) in enumerate(results_list):
        ax = axes[i]
        ax.scatter(x_data, y_data, color='red', label='Data Points', zorder=5)
        
        n_bases = len(weights)
        y_curve = []
        for x in x_curve:
            y = sum(weights[j] * (x**(n_bases - 1 - j)) for j in range(n_bases))
            y_curve.append(y)
            
        ax.plot(x_curve, y_curve, color='black', label=f'{method_name} Line', linewidth=1)
        ax.set_title(f"{method_name}")
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.legend()
        ax.set_facecolor('#E0E0E0') 
        ax.grid(color='white')
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    filepath = "data.txt"
    n_bases = int(input("請輸入多項式基底數量 n: "))
    lambda_val = float(input("請輸入 lambda 值: "))
    
    try:
        x_data, y_data = read_data(filepath)
        
        #LSE
        lse_weights = closed_form_lse(x_data, y_data, n_bases, lambda_val)
        lse_error = calculate_error(x_data, y_data, lse_weights)
        print_result("LSE", lse_weights, lse_error)
        
        #Steepest Descent
        sd_weights = steepest_descent(x_data, y_data, n_bases, lambda_val)
        sd_error = calculate_error(x_data, y_data, sd_weights)
        print_result("Steepest Descent", sd_weights, sd_error)
        
        #執行 Newton's Method
        newton_weights = newtons_method(x_data, y_data, n_bases)
        newton_error = calculate_error(x_data, y_data, newton_weights)
        print_result("Newton's Method", newton_weights, newton_error)
        
        results_to_plot = [
            ("Closed-Form LSE", lse_weights),
            ("Steepest Descent", sd_weights),
            ("Newton's Method", newton_weights)
        ]
        
        plot_all_results(x_data, y_data, results_to_plot)
        
    except FileNotFoundError:
        print("找不到指定的檔案，請確認路徑是否正確。")
    except Exception as e:
        print(f"發生錯誤: {e}")