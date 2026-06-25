import math
import os

def calculate_binomial_likelihood(N, m):
    if N == 0:
        return 0.0
    p = m / N 
    # C(N, m) * p^m * (1-p)^(N-m)
    likelihood = math.comb(N, m) * (p ** m) * ((1 - p) ** (N - m))
    return likelihood

def online_learning(filepath, a, b):
    if not os.path.exists(filepath):
        print(f"Error: 找不到檔案 {filepath}")
        return
    with open(filepath, 'r') as f:
        lines = f.read().splitlines()
        
    for i, line in enumerate(lines):
        if not line.strip(): 
            continue
        N = len(line)
        m = line.count('1') 
        zeros = N - m 
        likelihood = calculate_binomial_likelihood(N, m)
        print(f"case {i+1}: {line}")
        print(f"Likelihood: {likelihood}")
        print(f"Beta prior:     a = {a} b = {b}")
        
        a += m
        b += zeros
        print(f"Beta posterior: a = {a} b = {b}\n")

if __name__ == "__main__":
    test_file = 'coin_toss.txt'
    initial_a = int(input("Beta 先驗參數 a: "))
    initial_b = int(input("Beta 先驗參數 b: "))
    print(f"Case : a = {initial_a}, b = {initial_b}")
    online_learning(test_file, initial_a, initial_b)
    
