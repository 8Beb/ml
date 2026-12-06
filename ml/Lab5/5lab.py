import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score

mice_data = fetch_ucirepo(id=342)
X = mice_data.data.features.select_dtypes(include=[np.number])
y = mice_data.data.targets.values.ravel()

imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

print(f"Данные загружены: {X_imputed.shape[0]} мышей, {X_imputed.shape[1]} белков.")
print(f"Количество реальных классов: {len(np.unique(y))}\n")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Обучение алгоритмов кластеризации...")
n_clusters = 8 

kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

agg = AgglomerativeClustering(n_clusters=n_clusters)
labels_agg = agg.fit_predict(X_scaled)

dbscan = DBSCAN(eps=5.0, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

models = ['K-Means', 'Agglomerative', 'DBSCAN']
labels_list = [labels_kmeans, labels_agg, labels_dbscan]

sil_scores = []
ari_scores = []

print("\n--- Результаты экспериментов ---")
for name, labels in zip(models, labels_list):
    n_found_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    
    if n_found_clusters > 1:
        sil = silhouette_score(X_scaled, labels)
    else:
        sil = 0.0 
        
    ari = adjusted_rand_score(y, labels)
    
    sil_scores.append(sil)
    ari_scores.append(ari)
    
    print(f"[{name}]")
    print(f"  Кластеров найдено: {n_found_clusters}")
    print(f"  Silhouette Score (качество силуэта): {sil:.4f}")
    print(f"  Adjusted Rand Index (сходство с реальностью): {ari:.4f}")

plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
y_numeric = pd.factorize(y)[0]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_numeric, cmap='tab10', s=20, alpha=0.8)
plt.title('Истинные классы мышей (Ground Truth)')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.grid(True)

plt.subplot(2, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_kmeans, cmap='tab10', s=20, alpha=0.8)
plt.title(f'K-Means (ARI: {ari_scores[0]:.2f})')
plt.xlabel('PCA Component 1')
plt.grid(True)

plt.subplot(2, 2, 3)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_agg, cmap='tab10', s=20, alpha=0.8)
plt.title(f'Иерархическая кластеризация (ARI: {ari_scores[1]:.2f})')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.grid(True)

plt.subplot(2, 2, 4)
x_bars = np.arange(len(models))
width = 0.35
plt.bar(x_bars - width/2, sil_scores, width, label='Silhouette Score', color='skyblue')
plt.bar(x_bars + width/2, ari_scores, width, label='Adjusted Rand Index (ARI)', color='lightcoral')
plt.xticks(x_bars, models)
plt.title('Сравнение качества алгоритмов')
plt.ylabel('Оценка метрики')
plt.legend()
plt.grid(axis='y')

plt.tight_layout()
plt.show()