import pandas as pd
import numpy as np

try:
    df = pd.read_csv('blogData_train.csv', header=None)
except FileNotFoundError:
    print("Ошибка")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

def custom_train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    
    indices = np.random.permutation(len(X))
    
    test_samples = int(len(X) * test_size)
    
    test_indices = indices[:test_samples]
    train_indices = indices[test_samples:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

X_train, X_test, y_train, y_test = custom_train_test_split(X, y, test_size=0.2)

print(f"Размер обучающей выборки: {X_train.shape[0]} строк")
print(f"Размер тестовой выборки: {X_test.shape[0]} строк")
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

y_train_pred = lr_model.predict(X_train_scaled)
y_test_pred = lr_model.predict(X_test_scaled)

r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)

print(f"Точность (R2) на обучающей выборке: {r2_train:.4f}")
print(f"Точность (R2) на тестовой выборке: {r2_test:.4f}")
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt

X_train_sub = X_train_scaled[:, :10]
X_test_sub = X_test_scaled[:, :10]

degrees = [1, 2, 3, 4] 
train_scores_poly = []
test_scores_poly = []

for d in degrees:
    poly = PolynomialFeatures(degree=d)
    X_train_poly = poly.fit_transform(X_train_sub)
    X_test_poly = poly.transform(X_test_sub)
    
    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    
    train_scores_poly.append(r2_score(y_train, model.predict(X_train_poly)))
    test_scores_poly.append(r2_score(y_test, model.predict(X_test_poly)))

plt.figure(figsize=(10, 6))
plt.plot(degrees, train_scores_poly, marker='o', label='Обучающая выборка (Train)')
plt.plot(degrees, test_scores_poly, marker='s', label='Тестовая выборка (Test)')
plt.title('Зависимость точности от степени полинома (на 10 признаках)')
plt.xlabel('Степень полинома')
plt.ylabel('Точность (R^2)')
plt.xticks(degrees)
plt.legend()
plt.grid(True)
plt.show()
from sklearn.linear_model import Ridge

alphas = np.logspace(-1, 4, 20)

train_scores_reg = []
test_scores_reg = []

for a in alphas:
    ridge_model = Ridge(alpha=a)
    ridge_model.fit(X_train_scaled, y_train)
    
    train_scores_reg.append(r2_score(y_train, ridge_model.predict(X_train_scaled)))
    test_scores_reg.append(r2_score(y_test, ridge_model.predict(X_test_scaled)))

plt.figure(figsize=(10, 6))

plt.semilogx(alphas, train_scores_reg, marker='o', label='Обучающая выборка (Train)')
plt.semilogx(alphas, test_scores_reg, marker='s', label='Тестовая выборка (Test)')
plt.title('Зависимость точности от коэффициента регуляризации (Ridge)')
plt.xlabel('Коэффициент регуляризации (alpha) - лог. шкала')
plt.ylabel('Точность (R^2)')
plt.legend()
plt.grid(True)
plt.show()