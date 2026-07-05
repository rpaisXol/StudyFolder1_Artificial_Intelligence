import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris

# iris 데이터 세트 로드
iris = load_iris()
X = iris.data
y = iris.target

print(iris.feature_names)
print(iris.target_names)

# PCA 모델 초기화
pca = PCA(n_components=2)

# 주성분 분석 수행
x_pca = pca.fit_transform(X)

# 주성분 분석 결과 시각화
plt.figure(figsize=(8, 6))
for i, c, in zip(np.unique(y), ['red', 'green', 'blue']):
    plt.scatter(x_pca[y == i, 0], x_pca[y == i, 1], c=c, label=iris.target_names[i], edgecolors='k', alpha=0.7)

plt.title('PCA of Iris Dataset')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.show()

"""
- 붓꽃의 품종에 대한 꽃바침(sepal)의 길이와 넓이, 꽃잎의 길이와 넓이 데이터를 가지고, 3가지 품종을 예측하기 위한 데이터를 이용한다.
- 원본 데이터는 4개의 특징(꽃바침의 길이와 넓이, 꽃잎의 길이와 넓이)을 갖고 있다.
- PCA를 이용하여, 4개의 특징을 2개로 줄여서, 그래프를 시각화하고, 품종 3개는 색상으로 표시
- 서로 구분되는 특징은 보존하면서, 하나의 화면에 3개의 품종을 구분하여 표시할 수 있음.
"""