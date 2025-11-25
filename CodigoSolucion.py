import numpy as np
import matplotlib.pyplot as plt

# --- 1. DEFINICIÓN DE FUNCIONES ---

def f1(x): return x ** 3 - np.exp(0.8 * x) - 20
def df1(x): return 3 * x ** 2 - 0.8 * np.exp(0.8 * x)

def f2(x): return 3 * np.sin(0.5 * x) - 0.5 * x + 2
def df2(x): return 1.5 * np.cos(0.5 * x) - 0.5

def f3(x): return x ** 3 - (x ** 2) * np.exp(-0.5 * x) - 3 * x + 1 
def df3(x):
    term_middle = 2 * x * np.exp(-0.5 * x) + (x ** 2) * (-0.5) * np.exp(-0.5 * x)
    return 3 * x ** 2 - term_middle - 3

def f4(x): return (np.cos(x)) ** 2 - 0.5 * x * np.exp(0.3 * x) + 5
def df4(x):
    term_exp = 0.5 * (1 * np.exp(0.3 * x) + x * 0.3 * np.exp(0.3 * x))
    return -np.sin(2 * x) - term_exp


# --- 2. IMPLEMENTACIÓN DE MÉTODOS NUMÉRICOS ---

def metodo_biseccion(f, a, b, tol=1e-6, max_iter=100):
    if f(a) * f(b) >= 0:
        return None, 0, "Fallo (Intervalo sin cambio de signo)"
    
    iter_count = 0
    x_mid = a
    for i in range(max_iter):
        iter_count += 1
        x_mid = (a + b) / 2
        fx = f(x_mid)
        
        if abs(fx) < tol or (b - a) / 2 < tol:
            return x_mid, iter_count, "Éxito"
            
        if f(a) * fx < 0:
            b = x_mid
        else:
            a = x_mid
            
    return x_mid, iter_count, "Max Iter"

def metodo_newton(f, df, x0, tol=1e-6, max_iter=100):
    x = x0
    iter_count = 0
    for i in range(max_iter):
        iter_count += 1
        fx = f(x)
        dfx = df(x)
        
        if abs(dfx) < 1e-10: 
            return None, iter_count, "Fallo (Derivada 0)"
            
        x_new = x - fx/dfx
        error = abs(x_new - x)
        
        if error < tol:
            return x_new, iter_count, "Éxito"
            
        x = x_new
        
    return x, iter_count, "Max Iter"

def metodo_secante(f, x0, x1, tol=1e-6, max_iter=100):
    iter_count = 0
    for i in range(max_iter):
        iter_count += 1
        fx0 = f(x0)
        fx1 = f(x1)
        
        if abs(fx1 - fx0) < 1e-10:
            return None, iter_count, "Fallo (División por 0)"
            
        # Fórmula de la Secante
        x2 = x1 - fx1 * (x1 - x0) / (fx1 - fx0)
        error = abs(x2 - x1)
        
        if error < tol:
            return x2, iter_count, "Éxito"
            
        x0 = x1
        x1 = x2
        
    return x2, iter_count, "Max Iter"


# --- 3. LÓGICA DE COMPARACIÓN Y GRÁFICOS ---

def comparar_y_graficar(f, df, label_eq, x_a, x_b):
    print(f"\n{'='*60}")
    print(f"ANÁLISIS: {label_eq}")
    print(f"Intervalo sugerido: [{x_a}, {x_b}]")
    print(f"{'='*60}")
    print(f"{'MÉTODO':<15} | {'RAÍZ':<12} | {'ITERACIONES':<12} | {'ESTADO':<10}")
    print("-" * 60)

    # 1. Ejecutar Métodos
    # Bisección usa el intervalo [x_a, x_b]
    r_bis, i_bis, s_bis = metodo_biseccion(f, x_a, x_b)
    
    # Newton usa el punto medio o uno de los extremos como semilla
    x0_newton = (x_a + x_b) / 2
    r_new, i_new, s_new = metodo_newton(f, df, x0_newton)
    
    # Secante usa los extremos del intervalo como semillas
    r_sec, i_sec, s_sec = metodo_secante(f, x_a, x_b)

    # 2. Imprimir Tabla
    def print_row(name, r, i, s):
        r_str = f"{r:.6f}" if r is not None else "---"
        print(f"{name:<15} | {r_str:<12} | {i:<12} | {s:<10}")

    print_row("Bisección", r_bis, i_bis, s_bis)
    print_row("Newton", r_new, i_new, s_new)
    print_row("Secante", r_sec, i_sec, s_sec)

    # 3. Graficar
    x = np.linspace(x_a - 1, x_b + 1, 400)
    y = f(x)

    plt.figure(figsize=(8, 4))
    plt.plot(x, y, label='f(x)', color='blue', linewidth=2)
    plt.axhline(0, color='black', linewidth=1, linestyle='--')
    plt.axvline(0, color='black', linewidth=1, linestyle='--')
    
    # Marcar la raíz encontrada (usamos la de Newton si existe, sino Bisección)
    raiz_final = r_new if r_new else r_bis
    if raiz_final:
        plt.plot(raiz_final, f(raiz_final), 'ro', markersize=8, label=f'Raíz ≈ {raiz_final:.4f}')

    plt.title(f"Gráfica: {label_eq}")
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

# --- MAIN ---
if __name__ == "__main__":
    
    # Ejercicio 1: x^3 - e^(0.8x) = 20
    # Intervalo [0, 5] encierra la raíz cercana a 3.2
    comparar_y_graficar(f1, df1, "x^3 - e^(0.8x) - 20", 0, 5)

    # Ejercicio 2: 3sin(0.5x) - 0.5x + 2 = 0
    # Intervalo [5, 7] encierra la raíz cercana a 6.1
    # Nota: [-10, 10] es muy grande para bisección si hay múltiples raíces, reducimos el foco.
    comparar_y_graficar(f2, df2, "3sin(0.5x) - 0.5x + 2", 5, 7)

    # Ejercicio 3: x^3 - x^2*e^(-0.5x) - 3x + 1 = 0
    # Intervalo [1, 3] para la raíz positiva principal
    comparar_y_graficar(f3, df3, "x^3 - x^2e^(-0.5x) - 3x + 1", 1, 3)

    # Ejercicio 4: cos^2 x - 0.5x * e ^ (0.3x) + 5 = 0
    # Intervalo [2, 6]
    comparar_y_graficar(f4, df4, "cos^2(x) - ... + 5", 2, 6)