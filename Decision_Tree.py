from sklearn.tree import DecisionTreeClassifier, export_text
import pandas as pd
from sklearn.tree import export_graphviz
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
import graphviz

# 날씨 데이터 생성
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Mild', 'Mild', 'Cool', 'Mild', 'Mild', 'Hot', 'Mild', 'Hot'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Windy': [False, True, False, False, False, True, True, False, False, False, True, True, False, True],
    'Play': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(data)

# 특성과 레이블 분리
X = df.drop('Play', axis=1)
y = df['Play']

# 범주형 변수를 숫자로 변환(원-핫 인코딩)
X_encoded = pd.get_dummies(X)

# 결정 트리 모델 생성 및 훈련
model = DecisionTreeClassifier()
model.fit(X_encoded, y)

# 결정트리 시각화
plt.figure(figsize=(12, 8))
plot_tree(model, filled=True, feature_names=list(X_encoded.columns), class_names=['No', 'Yes'], rounded=True)
plt.show()