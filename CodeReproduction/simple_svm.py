import numpy as np
from keras.datasets import mnist
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ---------- 数据 ----------
def get_minist_data():
    '''
    把 MNIST 手写数字数据集只保留 0 和 1 两类图像
    先压平成 784 维向量
    再用 PCA 降到 20 维
    最后加上截距维
    切成 7:3 的训练/测试集
    返回给后续分类器用
    '''
    # data load
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()
    train_image01 = train_images[np.where(train_labels <= 1)[0]]
    train_label01 = train_labels[np.where(train_labels <= 1)[0]] # (12665,28,28)

    train_image01_flat = train_image01.reshape(train_image01.shape[0], 784) # (12665, 784)
    print('Sample number', train_image01.shape[0])
    # PCA dimension reduction
    # Create a model
    pca = PCA(n_components=20)  # n_components
    # #train_image01_flat.shape
    reduced_train_image01_flat = pca.fit_transform(train_image01_flat)
    #print(reduced_train_image01_flat) #(12665, 20)
    one = np.zeros(len(reduced_train_image01_flat)) + 1
    reduced_train_image01_flat = np.column_stack((reduced_train_image01_flat, one))  # Extended dimension (12665, 21)
    #print(reduced_train_image01_flat[0])
    # Divide the train set and test set
    X_train, X_test, y_train, y_test = train_test_split(reduced_train_image01_flat, train_label01, test_size=0.3,
                                                        shuffle=True, random_state=3)
    # 
    X_train = X_train.astype(np.float64)
    y_train = y_train.astype(np.int64)
    X_test = X_test.astype(np.float64)
    y_test = y_test.astype(np.int64)
    return  X_train, X_test, y_train, y_test

def get_iris_data():# Load the iris dataset
    """
    自定义的 Iris 数据准备函数
    保留前两类 setosa 与 versicolor
    并把标签改成 ±1
    同时给样本加了一列常数 1 方便做线性模型的截距项
    """
    iris = datasets.load_iris()
    #The size of iris.data is 150*4, representing 4 features. Here, we can only choose the last two types of features x = iris.data[:, [2, 3]]
    x = iris.data   # type: ignore
    y = iris.target  # type: ignore
    first_id = list(y).index(2)
    #x = np.trunc(x[:first_id - 1])# round
    x = x[:first_id - 1]  
    one = np.zeros(len(x))+1
    x = np.column_stack((x,one))#Extended dimension
    #print(x, type(x))
    y = y[:first_id - 1]#observe data and choose label：0，1
    #y = -(y*(-2)+1)#translate label:0 to label:-1
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=True, random_state=2)
    x_train = x_train.astype(np.float64)
    y_train = y_train.astype(np.int64)
    x_test = x_test.astype(np.float64)
    y_test = y_test.astype(np.int64)
    return  x_train, x_test, y_train, y_test

def get_breast_data():
    '''
    乳腺癌分类数据预处理函数
    数据集做成标准二分类数据集
    并加工成带截距维、已标准化、标签为 ±1 的训练/测试集
    供后续线性模型使用
    '''
    X, y = datasets.load_breast_cancer(return_X_y=True)
    #y = 2 * y - 1 # type: ignore

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)  # 1

    sc_X = StandardScaler()
    X_train = sc_X.fit_transform(X_train)
    X_test = sc_X.transform(X_test)
    one = np.zeros(len(X_train)) + 1
    X_train = np.column_stack((X_train, one))  
    one = np.zeros(len(X_test)) + 1
    X_test = np.column_stack((X_test, one)) 
    x_train = X_train.astype(np.float64)
    y_train = y_train.astype(np.int64)
    x_test = X_test.astype(np.float64)
    y_test = y_test.astype(np.int64)
    return x_train, x_test, y_train, y_test


import numpy as np

class LinearSVM:

    def __init__(self, lr = 0.1 ,thr = 1e-2 ,eps = 0.1, max_epoch=30, verbose=True):
        self.lr = lr              
        self.thr = thr
        self.eps = eps 
        self.max_epoch = max_epoch
        self.verbose = verbose
        self.w = None
        self.margin  = None
        self.loss_history = []

    # ---------------- 训练 ----------------
    def fit(self, X, y):
        m, d = X.shape
        y = y * 2 - 1          # 把 0/1 标签 -> -1/1
        w = np.zeros(d, dtype=np.float64)
        
        epoch = 0

        while (epoch < self.max_epoch):
            cost = np.float64(0)
            g = self.G(w)
            #perm = np.random.permutation(m) # 打乱样本而已，还是m个,原文按顺序写的
            for i in range(m):
                xi, yi = X[i], y[i]
                if self.isG(yi,w,xi): # 梯度更新条件
                    self.UpdateG(g,yi,xi,w) 
                    cost = self.UpdateCostP(cost)
            cost = self.UpdateCostT(cost,w)
            self.loss_history.append(cost)
            w = self.UpdateW(w,g)
            if self.verbose:
                print(f'epoch {epoch+1:02d}  cost={cost:.6f}')
            if cost < self.thr: 
                break
            epoch += 1
        self.w = w
        return self

    # ---------------- 预测 ----------------
    def predict(self, X):
        return (X @ self.w > 0).astype(int)   # 返回 0/1

    # ---------------- 打分 ----------------
    def score(self, X, y):
        return (self.predict(X) == y).mean()
    
    # ---------------- fit任务拆分 -------------
    def G(self,w):
        return (self.eps*w).astype(np.float64)

    def isG(self,yi,w,xi):
        self.margin = yi * np.dot(w, xi)
        return self.margin <= 1
    
    def UpdateG(self,g,yi,xi,w):
        g -= xi * yi
        w = w - self.lr * g # 权重  根据梯度更新

    def UpdateCostT(self, cost, w):
        return (cost + self.eps * 0.5 * np.sum(w ** 2)).astype(np.float64)
    
    def UpdateCostP(self,cost):
        return (cost + 1 - self.margin).astype(np.float64)
    
    def UpdateW(self,w,g):
        return (w - self.lr*g).astype(np.float64)


# ============ 使用示例（假设前面已有 X_train 等） ============
if __name__ == '__main__':
    # 这里用你自己的 get_minist_data() 拿到数据
    X_train, X_test, y_train, y_test = get_breast_data()
    svm = LinearSVM(max_epoch=100, verbose=True)
    svm.fit(X_train, y_train)

    train_acc = svm.score(X_train, y_train)
    test_acc  = svm.score(X_test, y_test)
    print(f'训练集准确率 {train_acc:.4f}  测试集准确率 {test_acc:.4f}')
    # ========== 1. 画损失曲线 ==========
    plt.figure(figsize=(4, 3))
    plt.plot(svm.loss_history, lw=1.8)
    plt.xlabel('Epoch')
    plt.ylabel('Hinge Loss')
    plt.title('LinearSVM Training Loss')
    plt.tight_layout()
    plt.savefig('svm_loss.pdf'); plt.savefig('svm_loss.png', dpi=300)
    plt.show()

    # ========== 2. 画准确率曲线 ==========
    acc_history = []          # 每个 epoch 结束测一次
    for epoch in range(1, svm.max_epoch + 1):
        svm.max_epoch = epoch # 偷懒：逐 epoch 训练
        svm.fit(X_train, y_train)
        acc_history.append((
            svm.score(X_train, y_train),
            svm.score(X_test,  y_test)
        ))
    acc_history = np.array(acc_history)
    plt.figure(figsize=(4, 3))
    plt.plot(acc_history[:, 0], label='Train Acc', lw=1.8)
    plt.plot(acc_history[:, 1], label='Test  Acc', lw=1.8)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('LinearSVM Accuracy')
    plt.legend(); plt.tight_layout()
    plt.savefig('svm_acc.pdf'); plt.savefig('svm_acc.png', dpi=300)
    plt.show()

    # ========== 3. 混淆矩阵 ==========
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    y_pred = svm.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=['N', 'P'])
    disp.plot(cmap='Blues')
    plt.title('Confusion Matrix on Test Set')
    plt.savefig('svm_cm.pdf'); plt.savefig('svm_cm.png', dpi=300)
    plt.show()


'''
Xtr, Xte, ytr, yte = get_minist_data()


# 1. 选模型：线性核最快，线性可分足够；如果你嫌慢可换 LinearSVC
model = SVC(kernel='linear', C=1.0)

# 2. 训练
model.fit(Xtr, ytr)

# 3. 预测
y_pred = model.predict(Xte)

# 4. 评估
print('Accuracy:', accuracy_score(yte, y_pred))
print(classification_report(yte, y_pred, digits=4))'''
