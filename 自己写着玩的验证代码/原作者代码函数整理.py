import numpy as np
import random
from gmpy2 import gmpy2
import time

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from keras.datasets import mnist




# ========================================= 抓数据 =================================================================================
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
    train_label01 = train_labels[np.where(train_labels <= 1)[0]]

    train_image01_flat = train_image01.reshape(train_image01.shape[0], 784)
    print('Sample number', train_image01.shape[0])
    # PCA dimension reduction
    # Create a model
    pca = PCA(n_components=20)  # n_components
    # #train_image01_flat.shape
    reduced_train_image01_flat = pca.fit_transform(train_image01_flat)
    print(reduced_train_image01_flat[0])
    one = np.zeros(len(reduced_train_image01_flat)) + 1
    reduced_train_image01_flat = np.column_stack((reduced_train_image01_flat, one))  # Extended dimension
    print(reduced_train_image01_flat[0])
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
    y = -(y*(-2)+1)#translate label:0 to label:-1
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
    y = 2 * y - 1 # type: ignore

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
# =========================================== 数学方法 ==========================================================

def get_prime(rs):
    '''
    随机生成一个大素数 p
    并且要求 (p-1)/2 也是素数
    也就是生成一个安全素数

    ！！！
    问题发现
    这里mpz_urandomb函数会生成n位二进制数
    但是n位中可能存在前面k位是前导0的情况
    我甚至不理解为什么还会有超出位数的情况
    解释：可能只是想找一个大素数，位数写大一点就行？
    需要明白的是
    这个可能只是一个demo
    个人用 加快速率用32
    '''
    p = gmpy2.mpz_urandomb(rs, 512)
    #print(p,len(p))
    while not gmpy2.is_prime(p) & gmpy2.is_prime((p-1)//2):
        p = p + 1
    return p


# ============================================== 函数族A ===============================================================
'''
分布式 / 部分解密（Partial Decryption） + 同态加法（Homomorphic Addition） 的 Paillier 同态加密方案 的 变体实现
把 Paillier 加密后的密文，拆成两个部分解密结果，再合并还原出明文，并支持矩阵形式处理

具体分析见 函数族A.md
'''
def L(x, n):
    '''
    算式，不清楚
    '''
    return (x - 1) // n

def partialR(pk,c1,c2):
    '''
    c1,c2: 中间态矩阵中各个对应位置的值

    return:
    返回单个明文m
    '''
    [n,g] = pk # n 是模数（RSA 模，等于 p·q） g 是生成元（通常取 n+1 简化版）
    a = c1 * c2 % (n ** 2)
    m = L(a,n)
    return m

def partialcombine(pk,c1,c2):
    '''
    c1,c2: 密文矩阵1和2

    return:
    明文矩阵，形状不变
    '''
    m = []
    for i in range(c1.shape[0]) :
        for j in range (c1.shape[1]):
            x = int(partialR(pk,c1[i][j],c2[i][j]))
            m.append(x) 
    m = np.array(m).reshape(c1.shape[0],c1.shape[1])
    return m

def partialD(pk,sk,c):
    '''
    c:密文，单个数字
    这里是代码计算，但原理推导不清楚
    
    return:
    处理过的中间态密文
    '''
    [n,g] = pk # n 是模数（RSA 模，等于 p·q） g 是生成元（通常取 n+1 简化版）
    m = gmpy2.powmod(c,sk,n**2) #把密文 c 做 模幂：c^sk mod n²
    return m

def partialdec(pk,sk,c):
    '''
    c:密文，矩阵

    return:
    中间态密文矩阵，形状不变
    '''
    m = []
    for i in range(c.shape[0]) :
        for j in range (c.shape[1]):
            ciphertext = int(c[i][j])
            x = int(partialD(pk, sk, ciphertext))
            m.append(x)
    m = np.array(m).reshape(c.shape[0],c.shape[1])
    return m

def pdec(c,lmd1,lmd2,pk):
    '''
    论文中
    PDec()  &  DDec()  部分的pipline
    '''
    Partial_c_Wb_1 = partialdec(pk, lmd1, c)# 原文：输出的是partially decrypted ciphertexts
    Partial_c_Wb_2 = partialdec(pk, lmd2, c)# 同上 就是DDec()
    Partial_c_Wb = partialcombine(pk, Partial_c_Wb_1, Partial_c_Wb_2) / (10 ** 12) # PDec()
    return(Partial_c_Wb.astype(np.float64))

# ============================= TMP1 ====================================
# link ==> 数学方法.get_prime()
def keygen():
    '''
    密钥生成
    返回公私钥对

    对应PCTD密钥生成
    '''
    rs = gmpy2.random_state(int(time.time()))
    p = get_prime(rs)
    q = get_prime(rs)

    n = p * q

    lmd = (p - 1) * (q - 1) // 2
    a = random.randint(1,n**2) # 随机从1到N^2
    g = -gmpy2.powmod(a,2*n,n**2) # a^2n mod n^2 取负（加法逆元）

    pk = [n, g]

    sk = lmd
    return pk, sk
# ============================= TMP2 ==========================
def encipher(pk, plaintext):
    '''
    单个明文
    对应PCTD加密
    '''
    m = plaintext
    n, g = pk
    r = random.randint(1, n / 4)
    if m<=0:
        m = -1*m
    c = gmpy2.powmod(g,r,n**2) * (1 + m * n) % (n**2)
    return c

def enc(m,pk):
    '''
    是矩阵形式明文的加密
    '''
    c = []
    for i in range(m.shape[0]) :
        for j in range (m.shape[1]):
            plaintext = int(m[i][j])
            x = int(encipher(pk, plaintext))
            c.append(x)
    c = np.array(c).reshape(m.shape[0],m.shape[1])
    return c


# =============================== TMP3 ===========================
def decipher(pk,sk,c):
    '''
    对应PCTD的解密，不过好像弃用了，不是双密钥片的解密格式
    '''

    n, g = pk
    lmd = sk
    m = L(gmpy2.powmod(c,lmd,n**2),n)
    m = m / lmd % n
    return m

def dec(c,pk,sk):
    m = []
    for i in range(c.shape[0]) :
        for j in range (c.shape[1]):
            ciphertext = int(c[i][j])
            x = int(decipher(pk, sk, ciphertext))
            m.append(x)
    m = np.array(m).reshape(c.shape[0],c.shape[1])
    return m

# ============================= TMP4 ================================
def secrekeySplit (pk,sk):
    '''
    对应PTCD的密钥分片
    '''
    lmd = sk
    n,g = pk
    s = (lmd * gmpy2.invert(lmd,n**2)) % (lmd * (n ** 2))#Modular inverse operation

    lmd1 = random.randint(1, s)
    lmd2 = s - lmd1

    return lmd1, lmd2

# ============================= TMP5 ===============================

g = -1# 占位，和pypbc有关
h = -1 # 
class pairing:
    def apply(self,*args):
        return -1
# 这也是占位，没有实际意义 还没装pypbc，也可以后续改装

def V_correctness_Ci(plain_C,g__wj,h__xijyi):#batch verification
    q_list = np.random.randint(1, 10, size=plain_C.shape[1])# p -> inf
    e1 = 1
    sum = 0
    #gmpy2.mpz(sum)
    for i in range(q_list.shape[0]):
        sum = sum +  int(q_list[i])*plain_C[0][i]
    e1=g**int(sum)#<class 'pypbc.Element'> 024F3E49
    h__q_xijyi = [1] * len(h__xijyi[0])#5
    for j in  range(len(h__xijyi[0])):#5
        temp_first = h__xijyi[0][j] ** int(q_list[j])
        for i in range(1,len(h__xijyi)):#79
            temp_first = temp_first * h__xijyi[i][j] ** int(q_list[j])#element  int gmpy2.powmod(int(h__xijyi[0][j]), int(q_list[j]), N ** 2) % N**2#
        h__q_xijyi[j] = temp_first
    eba = pairing.apply(g__wj[0],h__q_xijyi[0])
    for j in range(1,len(g__wj)):
        eba = eba * pairing.apply(g__wj[j],h__q_xijyi[j])
    return pairing.apply(e1, h)==eba

def V_correctness_Ci_V1(plain_C,g__wj,h__xijyi):#normal verification
    ver_list = []
    for i in range(plain_C.shape[1]):
        e1 = pairing.apply(g ** int(plain_C[0][i]), h)#heart (0,237)
        temp_first = pairing.apply(g__wj[0], h__xijyi[i][0])
        for j in range(len(h__xijyi[0])):  # 5
            temp_first = temp_first * pairing.apply(g__wj[j], h__xijyi[i][j])

        ver_list.append( temp_first == e1)
    return all(ver_list)