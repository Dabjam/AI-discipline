
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
import matplotlib.pyplot as plt

X = np.array([[-1, -1], [-2, -1], [-3, -2], [1, 1], [2, 1], [3, 2]])
y = np.array([0, 0, 0, 1, 1, 1])

print("Данные для обучения:")
print("Признаки X:")
print(X)
print("Метки y:", y)

# 2. СОЗДАНИЕ И ОБУЧЕНИЕ МОДЕЛИ
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

print("\nМодель обучена!")

# 3. ВИЗУАЛИЗАЦИЯ ДЕРЕВА РЕШЕНИЙ
plt.figure(figsize=(12, 8))
tree.plot_tree(model,
               feature_names=['Признак 1', 'Признак 2'],
               class_names=['Класс 0', 'Класс 1'],
               filled=True,
               rounded=True)
plt.title("Дерево решений для классификации")
plt.show()

# 4. ТЕКСТОВОЕ ПРЕДСТАВЛЕНИЕ ДЕРЕВА
print("\nТекстовое представление дерева:")
text_representation = tree.export_text(model, 
                                      feature_names=['Признак_1', 'Признак_2'])
print(text_representation)

# 5. ПРОГНОЗИРОВАНИЕ
print("\n--- ПРОГНОЗИРОВАНИЕ ---")

# Прогноз на обучающих данных (для проверки)
train_predictions = model.predict(X)
print("Прогнозы на обучающих данных:", train_predictions)

# Прогноз для новых данных
new_data = np.array([[0, 0], [-1, -2], [2, 2], [-2, 0]])
new_predictions = model.predict(new_data)
print("Новые данные для прогноза:")
print(new_data)
print("Прогнозы для новых данных:", new_predictions)

# 6. ОЦЕНКА ТОЧНОСТИ
accuracy = model.score(X, y)
print(f"\nТочность модели на обучающих данных: {accuracy:.2f} ({accuracy*100}%)")

# 7. ИНФОРМАЦИЯ О МОДЕЛИ
print("\n--- ИНФОРМАЦИЯ О МОДЕЛИ ---")
print(f"Глубина дерева: {model.get_depth()}")
print(f"Количество листьев: {model.get_n_leaves()}")
print(f"Важность признаков: {model.feature_importances_}")

# 8. ВЕРОЯТНОСТИ ПРИНАДЛЕЖНОСТИ К КЛАССАМ (для новых данных)
probabilities = model.predict_proba(new_data)
print("\nВероятности принадлежности к классам для новых данных:")
for i, (data_point, prob) in enumerate(zip(new_data, probabilities)):
    print(f"Данные {data_point}: Класс 0 = {prob[0]:.3f}, Класс 1 = {prob[1]:.3f}")