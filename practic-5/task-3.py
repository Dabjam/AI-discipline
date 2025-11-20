# Импорт библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn import tree

# 1. ЗАГРУЗКА ДАННЫХ
url = "https://raw.githubusercontent.com/likarajo/petrol_consumption/master/data/petrol_consumption.csv"
data = pd.read_csv(url)

print("=== ДАННЫЕ О ПОТРЕБЛЕНИИ ГАЗА ===")
print(f"Размер данных: {data.shape}")
print("\nПервые 5 строк:")
print(data.head())
print("\nИнформация о данных:")
print(data.info())
print("\nСтатистика данных:")
print(data.describe())

# 2. ПОДГОТОВКА ДАННЫХ
# Разделяем на признаки (X) и целевую переменную (y)
X = data.drop('Petrol_Consumption', axis=1)  # все колонки кроме потребления газа
y = data['Petrol_Consumption']  # целевая переменная - потребление газа

print(f"\nПризнаки (X): {X.columns.tolist()}")
print(f"Целевая переменная (y): Потребление газа")

# 3. РАЗДЕЛЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print(f"\n=== РАЗДЕЛЕНИЕ ДАННЫХ ===")
print(f"Обучающая выборка: {X_train.shape[0]} samples")
print(f"Тестовая выборка: {X_test.shape[0]} samples")

# 4. СОЗДАНИЕ И ОБУЧЕНИЕ МОДЕЛИ РЕГРЕССИИ
model = DecisionTreeRegressor(
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

print("\n✅ Модель регрессии обучена!")

# 5. ПРОГНОЗИРОВАНИЕ
y_pred = model.predict(X_test)

print("\n=== РЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ ===")
print("Фактические значения vs Предсказанные:")
results = pd.DataFrame({
    'Фактическое': y_test.values,
    'Предсказанное': y_pred,
    'Ошибка': np.abs(y_test.values - y_pred)
})
print(results.head(10))

# 6. ОЦЕНКА ТОЧНОСТИ МОДЕЛИ
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== ОЦЕНКА ТОЧНОСТИ МОДЕЛИ ===")
print(f"Среднеквадратичная ошибка (MSE): {mse:.2f}")
print(f"Средняя абсолютная ошибка (MAE): {mae:.2f}")
print(f"Коэффициент детерминации (R²): {r2:.4f}")
print(f"Точность модели: {r2*100:.2f}%")

# 7. ВИЗУАЛИЗАЦИЯ ДЕРЕВА РЕШЕНИЙ
plt.figure(figsize=(20, 10))
tree.plot_tree(
    model,
    feature_names=X.columns,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Дерево решений для регрессии потребления газа", fontsize=16)
plt.show()

# 8. ВАЖНОСТЬ ПРИЗНАКОВ
feature_importance = pd.DataFrame({
    'Признак': X.columns,
    'Важность': model.feature_importances_
}).sort_values('Важность', ascending=False)

print("\n=== ВАЖНОСТЬ ПРИЗНАКОВ ===")
print(feature_importance)

# 9. ВИЗУАЛИЗАЦИЯ ПРОГНОЗОВ
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Фактические значения')
plt.ylabel('Предсказанные значения')
plt.title('Фактические vs Предсказанные значения')

plt.subplot(1, 2, 2)
plt.barh(feature_importance['Признак'], feature_importance['Важность'])
plt.xlabel('Важность признака')
plt.title('Важность признаков в модели')
plt.tight_layout()
plt.show()

# 10. ПРОГНОЗ ДЛЯ НОВЫХ ДАННЫХ
print("\n=== ПРОГНОЗ ДЛЯ НОВЫХ ДАННЫХ ===")
new_data = pd.DataFrame({
    'Petrol_tax': [8.0, 7.5, 9.0],
    'Average_income': [4000, 4200, 3800],
    'Paved_Highways': [5000, 4800, 5200],
    'Population_Driver_licence(%)': [0.55, 0.60, 0.52]
})

new_predictions = model.predict(new_data)
new_data['Прогноз_потребления_газа'] = new_predictions
print(new_data)