import struct
import numpy as np
import os

def load_mnist_images(filename):
    with open(filename, 'rb') as f:
        magic_number = struct.unpack('>I', f.read(4))[0]
        num_images = struct.unpack('>I', f.read(4))[0]
        num_rows = struct.unpack('>I', f.read(4))[0]
        num_cols = struct.unpack('>I', f.read(4))[0]
        
        image_data = f.read(num_images * num_rows * num_cols)
        images = np.frombuffer(image_data, dtype=np.uint8)
        # 攤平為 1D 陣列 (784 個特徵) 方便計算
        images = images.reshape((num_images, num_rows * num_cols)) 
        return images

def load_mnist_labels(filename):
    with open(filename, 'rb') as f:
        magic_number = struct.unpack('>I', f.read(4))[0]
        num_items = struct.unpack('>I', f.read(4))[0]
        
        label_data = f.read(num_items)
        labels = np.frombuffer(label_data, dtype=np.uint8)
        return labels

class NaiveBayesClassifier:
    def __init__(self, mode=0):
        self.mode = mode
        self.num_classes = 10
        self.num_pixels = 28 * 28
        self.priors = np.zeros(self.num_classes)
        
        # Discrete mode: (類別, 像素位置, Bin 索引) -> 機率
        self.discrete_probs = np.zeros((self.num_classes, self.num_pixels, 32))
        
        # Continuous mode: (類別, 像素位置) -> mean, variance
        self.means = np.zeros((self.num_classes, self.num_pixels))
        self.variances = np.zeros((self.num_classes, self.num_pixels))

    def fit(self, X_train, y_train):
        num_samples = X_train.shape[0]
        
        # 1.Prior P(Y)
        for c in range(self.num_classes):
            self.priors[c] = np.sum(y_train == c) / num_samples
            
        # 2. Likelihood
        if self.mode == 0:
            print("Training in Discrete Mode...")
            X_binned = X_train // 8 # 將 0~255 切分進 32 個 Bins (每個大小為 8)
            
            for c in range(self.num_classes):
                X_c = X_binned[y_train == c]
                for p in range(self.num_pixels):
                    counts = np.bincount(X_c[:, p], minlength=32)
                    # 加入 Pseudocount 避免機率為 0 (Laplace smoothing)
                    counts = counts + 1 
                    self.discrete_probs[c, p, :] = counts / np.sum(counts)
                    
        elif self.mode == 1:
            print("Training in Continuous Mode...")
            for c in range(self.num_classes):
                X_c = X_train[y_train == c]
                self.means[c] = np.mean(X_c, axis=0) # 平均值
                self.variances[c] = np.var(X_c, axis=0) #變異數
                self.variances[c][self.variances[c] == 0] = 1e-4

    def predict(self, X_test, y_test):
        num_samples = X_test.shape[0]
        error_count = 0
        
        for i in range(num_samples):
            log_posts = np.zeros(self.num_classes)
            x = X_test[i]
            
            for c in range(self.num_classes):
                log_prior = np.log(self.priors[c])
                
                if self.mode == 0:
                    x_binned = x // 8
                    log_likelihood = np.sum(np.log(self.discrete_probs[c, np.arange(self.num_pixels), x_binned]))
                else:
                    mean = self.means[c]
                    var = self.variances[c]
                    #Log-Likelihood
                    log_likelihood = np.sum(-0.5 * np.log(2 * np.pi * var) - ((x - mean)**2) / (2 * var))
                # 貝氏定理：log(後驗) \propto log(概似度) + log(先驗)    
                log_posts[c] = log_likelihood + log_prior
            
            # Log-Sum-ExpMarginalize，轉換成總和為 1 的機率值避免 Underflow
            max_log_post = np.max(log_posts)
            log_sum = max_log_post + np.log(np.sum(np.exp(log_posts - max_log_post)))
            normalized_log_posts = log_posts - log_sum
            posteriors = np.exp(normalized_log_posts)
            
            pred = np.argmax(posteriors)
            ans = y_test[i]
            
            if pred != ans:
                error_count += 1
                
            print("Posterior (in log scale):")
            for c in range(self.num_classes):
                print(f"{c}: {posteriors[c]}")
            print(f"Prediction: {pred}, Ans: {ans}\n")
            
        error_rate = error_count / num_samples
        return error_rate

    def print_imagination(self):
        print("Imagination of numbers in Bayesian classifier:")
        for c in range(self.num_classes):
            print(f"{c}:")
            image = np.zeros(self.num_pixels, dtype=int)
            
            if self.mode == 0:
                # 以各 Bin 的中心值 (bin_idx * 8 + 4) 求期望值
                bin_centers = np.arange(32) * 8 + 4
                expected_values = np.sum(self.discrete_probs[c] * bin_centers, axis=1)
                image[expected_values >= 128] = 1 
            else:
                # Gaussian 的平均值為期望值
                image[self.means[c] >= 128] = 1
            
            for row in range(28):
                row_pixels = image[row * 28 : (row + 1) * 28]
                print(" ".join(str(p) for p in row_pixels))
            print()

if __name__ == "__main__":
    train_images_path = 'train-images.idx3-ubyte__'
    train_labels_path = 'train-labels.idx1-ubyte__'
    test_images_path = 't10k-images.idx3-ubyte__'
    test_labels_path = 't10k-labels.idx1-ubyte__'
    
    if os.path.exists(train_images_path):
        X_train = load_mnist_images(train_images_path)
        y_train = load_mnist_labels(train_labels_path)
        X_test = load_mnist_images(test_images_path)
        y_test = load_mnist_labels(test_labels_path)
        
        toggle_mode = 1
        
        nb_classifier = NaiveBayesClassifier(mode=toggle_mode)
        nb_classifier.fit(X_train, y_train)
        
        error_rate = nb_classifier.predict(X_test, y_test)
        
        nb_classifier.print_imagination()
        
        print(f"Error rate: {error_rate:.4f}")
        
    else:
        print("Error: 找不到 MNIST 檔案，請確認檔案已經正確放置於腳本同目錄下並檢查檔名！")