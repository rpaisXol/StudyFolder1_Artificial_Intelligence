import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.datasets import load_iris

# iris 데이터세트 로드
iris = load_iris()
X = iris.data
y = iris.target

# t-SNE 모델 초기화
tsne = TSNE(n_components=2, random_state=42)

# t-SNE 수행
X_tsne = tsne.fit_transform(X)

# t-SNE 결과 시각화
plt.figure(figsize=(8, 6))
for i, c in zip(np.unique(y), ['red', 'green', 'blue']):
    plt.scatter(X_tsne[y == i, 0], X_tsne[y == i, 1], label=f'Class {i}', alpha=0.7, c=c)

plt.title('t-SNE of Iris Dataset')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.legend()
plt.show()

"""
붓꽃 품종에 대한 PCA와 t-SNE를 이용한 시각화 결과를 비교하길 바란다.
비지도학습의 차원 축소를 통하여 지도학습을 위한 라벨링을 목적으로 시각화를 하는 것이라면,
PCA보다는 t-SNE가 군집의 모양이 더 잘 표현한 것으로 보인다.
"""