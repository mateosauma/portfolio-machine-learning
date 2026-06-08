import pandas as ped
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 1. SET DE DATOS HISTÓRICOS (Simulado de departamentos reales en Ljubljana)
# Muestra: [Metros_Cuadrados, Distancia_Centro_KM]
x_train = [[30,0.5], [45, 1.2], [25, 3.0], [60, 2.5], 
    [80, 0.2], [35, 1.8], [50, 4.0], [70, 1.0]]

# Precios correspondientes a los departamentos (en miles de euros)
y_train = [750, 850, 400, 950, 1500, 680, 600, 1200]

print("--- ENTRENANDO MODELO DE MACHINE LEARNING ---")

# 3. inicializar y entrenar modelo
# Aquí el algoritmo aplica álgebra y cálculo (mínimos cuadrados) para encontrar 
# la ecuación matemática que mejor se ajusta a los datos históricos.
model = LinearRegression()
model.fit(x_train, y_train)

print('modelo entrenado con éxito')
print(f'impacto por cada metro cuadrado: {model.coef_[0]:.2f}euros')
print(f'impacto por cada km de distancia al centro: {model.coef_[1]:.2f}euros')

# 3. HACER UNA PREDICCIÓN EN VIVO
# Supongamos que encontrás un departamento de 40 m² a 1.5 KM del centro:
nuevo_departamento = [[40, 1.5]]
precio_predicho = model.predict(nuevo_departamento)[0]
print("--- PREDICCIÓN EN VIVO ---")
print(f'Características del nuevo departamento: {nuevo_departamento[0][0]} m², {nuevo_departamento[0][1]} KM del centro')
print(f'Predicción de precio para departamento de 40m² a 1.5KM del centro: {precio_predicho:.2f} euros')

# 4. EVALUACIÓN DEL MODELO: ¿Qué tan preciso es?
# Hacemos que el modelo intente adivinar los mismos datos de entrenamiento para ver su margen de error

y_pred_train = model.predict(x_train)
error = mean_absolute_error(y_train, y_pred_train)
print(f"\n Margen de error en datos de entrenamiento: {error:.2f} euros")

# 5. VISUALIZACIÓN DE LA PRECISIÓN (Gráfico de dispersión)
plt.figure(figsize=(8,5))
plt.scatter(y_train, y_pred_train, color='#1f77b4',s=100, label = 'departamentos')
# Dibujamos una línea de referencia perfecta (Donde lo real = lo predicho)
plt.plot([min(y_train), max(y_train)], [min(y_train), max(y_train)], color='red', linestyle='--', label = 'predicción perfecta')

plt.title('Predicciones vs Realidad')
plt.xlabel('Precio Real (EU)', fontweight='bold')
plt.ylabel('Precio Predicho(EU)', fontweight='bold')
plt.legend()
plt.grid(True,alpha=0.3)

# Guardamos la métrica visual
plt.savefig('evaluacion_modelo.png', dpi=300, bbox_inches='tight')
print('Gráfico de evaluación guardado como evaluacion_modelo.png')
plt.show()