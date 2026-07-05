import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# 데이터 생성
data, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)

# KMeans 모델 초기화
kmeans = KMeans(n_clusters=4, random_state=42)

# 모델 학습
kmeans.fit(data)

# 클러스터 중심과 할당된 클러스터 시각화
plt.scatter(data[:, 0], data[:, 1], c=kmeans.labels_, cmap='viridis', s=50, alpha=0.8)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='red', marker='x', s=200, linewidths=3)
plt.title('KMeans Clustering')

# 군집 예측
_data = np.array([[-2.5, 5], [5, 7], [-7, -2], [-10, -10]])

predictions = kmeans.predict(_data)
plt.scatter(_data[:, 0], _data[:, 1], c=predictions, cmap='viridis', s=100, marker='^', alpha=0.8)
plt.show()
print(predictions)

"""
_data에 지정한 4개의 데이터 군집 번호를 출력하였다. 시각화 그림에서 세모로 표시된 것이 예측한 숫자이며,
포함된 군집과 같은 색상으로 표현하였다.

X 표시는 학습에 사용된 데잍처를 군집으로 분류한 후, 해당 군집의 중심을 표시한 것이다. _data에 숫자를 변경하거나 추가하여, 변화를 살펴봐라
"""