import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

x1_vals = np.linspace(-5, 5, 25)
x2_vals = np.linspace(-5, 5, 25)

X1, X2 = np.meshgrid(x1_vals, x2_vals)

Y = np.tan(X1 + X2) * np.sin(X1)

df_generated = pd.DataFrame({
    'x1': X1.flatten(),
    'x2': X2.flatten(),
    'y':  Y.flatten()
})

csv_filename = 'lab2_data.csv'
df_generated.to_csv(csv_filename, index=False)
print(f"Файл '{csv_filename}' успешно сгенерирован и сохранен (строк: {len(df_generated)}).")

df = pd.read_csv(csv_filename)

const_x2 = x2_vals[12] 
const_x1 = x1_vals[12]

df_slice_x1 = df[np.isclose(df['x2'], const_x2)]
df_slice_x2 = df[np.isclose(df['x1'], const_x1)]

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(df_slice_x1['x1'], df_slice_x1['y'], marker='o', linestyle='-', color='b')
plt.title(f'График y(x1) при константе x2 = {const_x2:.2f}')
plt.xlabel('x1')
plt.ylabel('y')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(df_slice_x2['x2'], df_slice_x2['y'], marker='o', linestyle='-', color='r')
plt.title(f'График y(x2) при константе x1 = {const_x1:.2f}')
plt.xlabel('x2')
plt.ylabel('y')
plt.grid(True)

plt.tight_layout()
plt.show()

print("\nСтатистика по столбцам:")

for col in ['x1', 'x2', 'y']:
    print(f"Столбец '{col}': Среднее = {df[col].mean():.4f}, Min = {df[col].min():.4f}, Max = {df[col].max():.4f}")


mean_x1 = df['x1'].mean()
mean_x2 = df['x2'].mean()

filtered_df = df[(df['x1'] < mean_x1) | (df['x2'] < mean_x2)]

new_csv_filename = 'lab2_filtered_data.csv'
filtered_df.to_csv(new_csv_filename, index=False)
print(f"\nОтфильтрованные данные сохранены в '{new_csv_filename}' (строк: {len(filtered_df)}).")

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_trisurf(df['x1'], df['x2'], df['y'], cmap='viridis', edgecolor='none')

ax.set_title('3D график функции y(x1, x2)')
ax.set_xlabel('X1')
ax.set_ylabel('X2')
ax.set_zlabel('Y')
fig.colorbar(surf, shrink=0.5, aspect=5)

plt.show()
