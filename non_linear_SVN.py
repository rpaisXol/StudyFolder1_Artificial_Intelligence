# 필요한 라이브러리 임포트
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 비선형 데이터 생성
X, y = make_circles(n_samples=300, noise=0.05, random_state=42)

# 데이터 시각화
plt.scatter(X[y == 0][:, 0], X[y==0][:, 1], label="Class 0", alpha=0.7)
plt.scatter(X[y == 1][:, 0], X[y==1][:, 1], label="Class 1", alpha=0.7)
plt.title("Non-linear Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()

# 데이터를 훈련 세트와 테스트 세트로 나누기
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# SVM 모델 생성 및 훈련(RBF 커널 사용)
svm_model = SVC(kernel='rbf', C=1.0)
svm_model.fit(X_train, y_train)

# 테스트 데이터로 예측
y_pred = svm_model.predict(X_test)

# 정확도 출력
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

# 서포트 벡터와 결정 경계 시각화
plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], color='blue', label='Class 0', alpha=0.7)
plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], color='red', label='Class 1', alpha=0.7)

# 서포트 벡터 표시
plt.scatter(svm_model.support_vectors_[:, 0], svm_model.support_vectors_[:, 1], 
            s=100, facecolors='none', edgecolors='k', label='Support Vectors', marker='o')

# 결정 경계 시각화
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()

# 결정 경계 생성
xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 100), np.linspace(ylim[0], ylim[1], 50))
Z = svm_model.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# 결정 경계 및 마진 시각화
plt.contourf(xx, yy, Z, colors='k', levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])

plt.title('SVM Classification with RBF Kernel for Non-linear Data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.show()