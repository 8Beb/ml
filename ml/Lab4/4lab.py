import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("Загрузка данных из файла")
df = pd.read_csv('spambase.data', header=None)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

print(f"Размер обучающей (Train): {X_train.shape[0]} строк")
print(f"Размер валидационной (Val): {X_val.shape[0]} строк")
print(f"Размер тестовой (Test): {X_test.shape[0]} строк\n")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("Обучение базовых моделей...")

perc_model = Perceptron(random_state=42)
perc_model.fit(X_train_scaled, y_train)
perc_test_acc = accuracy_score(y_test, perc_model.predict(X_test_scaled))

mlp_model = MLPClassifier(random_state=42, max_iter=500) 
mlp_model.fit(X_train_scaled, y_train)
mlp_test_acc = accuracy_score(y_test, mlp_model.predict(X_test_scaled))

print(f"Точность (Accuracy) Perceptron на тесте: {perc_test_acc:.4f}")
print(f"Точность (Accuracy) MLPClassifier на тесте: {mlp_test_acc:.4f}\n")

print("Проведение экспериментов (подождите, нейросети обучаются...)\n")

alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10]
alpha_scores = []
for a in alphas:
    model = MLPClassifier(alpha=a, random_state=42, max_iter=500)
    model.fit(X_train_scaled, y_train)
    alpha_scores.append(accuracy_score(y_val, model.predict(X_val_scaled)))

solvers = ['sgd', 'adam', 'lbfgs']
solver_scores = []
for s in solvers:
    model = MLPClassifier(solver=s, random_state=42, max_iter=500)
    model.fit(X_train_scaled, y_train)
    solver_scores.append(accuracy_score(y_val, model.predict(X_val_scaled)))

l_rates = [0.001, 0.01, 0.1, 0.5]
lr_scores = []
for lr in l_rates:
    model = MLPClassifier(solver='sgd', learning_rate_init=lr, random_state=42, max_iter=500)
    model.fit(X_train_scaled, y_train)
    lr_scores.append(accuracy_score(y_val, model.predict(X_val_scaled)))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].plot(alphas, alpha_scores, marker='o', color='b')
axes[0].set_xscale('log') 
axes[0].set_title('Влияние регуляризации (alpha)')
axes[0].set_xlabel('Alpha')
axes[0].set_ylabel('Точность на валидации')
axes[0].grid(True)

axes[1].bar(solvers, solver_scores, color=['orange', 'green', 'red'])
axes[1].set_title('Сравнение функций оптимизации')
axes[1].set_xlabel('Solver (Алгоритм)')
axes[1].set_ylim(0.8, 1.0) 
axes[1].grid(axis='y')

axes[2].plot(l_rates, lr_scores, marker='s', color='purple')
axes[2].set_xscale('log')
axes[2].set_title('Влияние коэф. обучения (при SGD)')
axes[2].set_xlabel('Learning Rate')
axes[2].grid(True)

plt.tight_layout()
plt.show()