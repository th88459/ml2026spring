import numpy as np
import struct
import math

# ==========================================
# 1. Data Loaders & Preprocessing
# ==========================================
def load_mnist_images(filename):
    with open(filename, 'rb') as f:
        magic_number = struct.unpack('>I', f.read(4))[0]
        num_images = struct.unpack('>I', f.read(4))[0]
        num_rows = struct.unpack('>I', f.read(4))[0]
        num_cols = struct.unpack('>I', f.read(4))[0]
        
        image_data = f.read(num_images * num_rows * num_cols)
        images = np.frombuffer(image_data, dtype=np.uint8)
        images = images.reshape((num_images, num_rows * num_cols)) 
        return images

def load_mnist_labels(filename):
    with open(filename, 'rb') as f:
        magic_number = struct.unpack('>I', f.read(4))[0]
        num_items = struct.unpack('>I', f.read(4))[0]
        
        label_data = f.read(num_items)
        labels = np.frombuffer(label_data, dtype=np.uint8)
        return labels

def binarize_images(images):
    return (images >= 128).astype(int)

# ==========================================
# 2. EM Algorithm 
# ==========================================
def print_unlabeled_classes(P_ki):
    print()
    bin_P_ki = (P_ki >= 0.5).astype(int)
    for k in range(len(P_ki)):
        print(f"class {k}:")
        img_2d = bin_P_ki[k].reshape(28, 28)
        for row in img_2d:
            print(" ".join(str(val) for val in row))
        print()

def em_algorithm(X, num_clusters=10, max_iter=10, tol=1e-4):
    num_samples, num_features = X.shape
    
    lambda_k = np.ones(num_clusters) / num_clusters
    P_ki = np.random.uniform(0.25, 0.75, (num_clusters, num_features))
    
    w = np.zeros((num_samples, num_clusters))
    eps = 1e-10
    
    for iteration in range(max_iter):
        old_P_ki = P_ki.copy()
        
        # --- E-step ---
        log_lambda = np.log(lambda_k + eps)
        log_P = np.log(P_ki + eps)
        log_1_minus_P = np.log(1.0 - P_ki + eps)
        
        log_w = log_lambda + X @ log_P.T + (1 - X) @ log_1_minus_P.T
        
        log_w_max = np.max(log_w, axis=1, keepdims=True)
        w_exp = np.exp(log_w - log_w_max)
        w = w_exp / np.sum(w_exp, axis=1, keepdims=True)
        
        # --- M-step ---
        N_k = np.sum(w, axis=0) 
        lambda_k = N_k / num_samples
        
        P_ki = (w.T @ X) / (N_k[:, None] + eps)
        P_ki = np.clip(P_ki, eps, 1.0 - eps)
        
        # --- Convergence Check ---
        diff = np.sum(np.abs(P_ki - old_P_ki))
        print_unlabeled_classes(P_ki)
        print(f"No. of Iteration: {iteration + 1}, Difference: {diff}")
        if diff < tol:
            break
            
    return w, P_ki, iteration + 1

# ==========================================
# 3. Label Assignment 
# ==========================================
def assign_label(real_labels, w):
    table = np.zeros((10, 10))  # shape: (real_label, cluster)
    mapping = np.zeros(10, dtype='uint32')

    # 向量化預測群集
    pred_clusters = np.argmax(w, axis=1)
    
    for i in range(len(real_labels)):
        table[real_labels[i], pred_clusters[i]] += 1

    for _ in range(10):
        index = np.argmax(table)
        cluster = index % 10
        real_label = index // 10
        mapping[real_label] = cluster
        
        # 阻斷重複配對
        table[real_label, :] = 0
        table[:, cluster] = 0

    return mapping

def print_labeled_imaginations(P_ki, mapping):
    print("\n--- Imaginations of Numbers ---")
    bin_P_ki = (P_ki >= 0.5).astype(int)
    
    for label in range(10):
        cluster = mapping[label]
        print(f"\nlabeled class {label}:")
        img_2d = bin_P_ki[cluster].reshape(28, 28)
        for row in img_2d:
            print(" ".join(str(val) for val in row))

# ==========================================
# 4. Evaluation
# ==========================================
def print_confusion_matrix(real_labels, w, mapping, iteration):
    confusion_matrix = np.zeros((10, 2, 2))
    correct = 0

    rev_mapping = np.zeros(10, dtype=int)
    for label in range(10):
        rev_mapping[mapping[label]] = label

    pred_clusters = np.argmax(w, axis=1)

    for idx in range(len(real_labels)):
        cluster = pred_clusters[idx]
        prediction = rev_mapping[cluster]
        real_label = real_labels[idx]

        for digit in range(10):
            if real_label != digit:
                if prediction == digit:
                    confusion_matrix[digit, 1, 0] += 1  # FP
                else:
                    confusion_matrix[digit, 1, 1] += 1  # TN
            else:
                if prediction == digit:
                    confusion_matrix[digit, 0, 0] += 1  # TP
                else:
                    confusion_matrix[digit, 0, 1] += 1  # FN

    for digit in range(10):
        print('------------------------------------------------------------------------------')
        print()
        print('Confusion Matrix {}'.format(digit))
        print("\t\t\tPredict number {}\tPredict not number {}".format(digit, digit))
        
        tp = int(confusion_matrix[digit, 0, 0])
        fn = int(confusion_matrix[digit, 0, 1])
        fp = int(confusion_matrix[digit, 1, 0])
        tn = int(confusion_matrix[digit, 1, 1])
        
        print("Is number {}\t\t    {}\t\t\t{}".format(digit, tp, fn))
        print("Isn't number {}\t\t    {}\t\t\t{}".format(digit, fp, tn))
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (fp + tn) if (fp + tn) > 0 else 0.0
        correct += tp
        
        print(f"\nSensitivity (Successfully predict number {digit})\t: {sensitivity:.5f}")
        print(f"Specificity (Successfully predict not number {digit}) : {specificity:.5f}")
        print()

    print('Total iteration to converge: {}'.format(iteration))
    print('Total error rate: {}'.format(1 - correct / len(real_labels)))

# ==========================================
# 5. Main Execution
# ==========================================
if __name__ == "__main__":
    image_file = 'train-images.idx3-ubyte___'
    label_file = 'train-labels.idx1-ubyte___'
    
    try:
        X_raw = load_mnist_images(image_file)
        Y_true = load_mnist_labels(label_file)
        print("Data loaded successfully.")
        
        X = binarize_images(X_raw)
        
        print("Training EM Algorithm...")
        w, P_ki, total_iterations = em_algorithm(X)
        
        mapping = assign_label(Y_true, w)
        print_labeled_imaginations(P_ki, mapping)
        print_confusion_matrix(Y_true, w, mapping, total_iterations)
        
    except FileNotFoundError:
        print(f"找不到檔案。請確認 {image_file} 和 {label_file} 是否在同一目錄下。")