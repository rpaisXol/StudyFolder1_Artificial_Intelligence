import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# 두 종류의 물체 데이터 생성
np.random.seed(42)

# 물체 A: (무게, 길이) - 무게는 30부터 70까지, 길이는 10부터 40까지
A_weight = np.random.uniform(30, 70, 100)
A_length = np.random.uniform(10, 40, 100)
A_data = np.column_stack((A_weight, A_length))
A_labels = np.zeros(100) # 물체 A는 라벨 0

# 물체 B: (무게, 길이) - 무게는 60부터 100까지, 길이는 20부터 50까지
B_weight = np.random.uniform(60, 100, 100)
B_length = np.random.uniform(20, 50, 100)
B_data = np.column_stack((B_weight, B_length))
B_labels = np.ones(100) # 물체 B는 라벨 1

# 전체 데이터 세트 생성
X = np.concatenate((A_data, B_data), axis=0)
y = np.concatenate((A_labels, B_labels))

# KNN 모델 생성 및 훈련
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X, y)

# 분류 결과를 시각화
plt.figure(figsize=(10, 6))

# 물체 A의 데이터 시각화
plt.scatter(A_weight, A_length, color='blue', label='Object A (Label 0)', edgecolors='k', alpha=0.7)


# 물체 B의 데이터 시각화
plt.scatter(B_weight, B_length, color='red', label='Object B (Label 1)', edgecolors='k', alpha=0.7)

# 새로운 물체의 데이터 생성
new_object = np.array([[65, 35]]) # 무게 65, 길이 35인 새로운 물체

# 새로운 물체를 모델에 입력하여 예측
prediction = knn_model.predict(new_object)

# 예측 결과 시각화
plt.scatter(new_object[:, 0], new_object[:, 1], label=f'New Object (Predicted: {int(prediction)})', color='red', marker='x', s=100)

plt.xlabel('Weight')
plt.ylabel('Length')
plt.title('KNN Classification of Objects')
plt.legend()
plt.show()

"""
위 KNN을 이용한 예제에서 K값은 5로 지정하였다. 파란색이 데이터 A, 노란색이 데이터 B이다.
새로운 입력 값인 무게 65, 길이 35인 물체가 A인지, B인지를 분류하는 KNN 학습 모델이다.
그래프에 표시된 것과 같이 가까운 주변 5개가 모두 노란색임을 물체 B로 분류되고, 예측값은 1로 출력된다.
(A는 0, B는 1로 출력함)
"""