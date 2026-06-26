import numpy as np
import matplotlib.pyplot as plt

# 1. Definiciaón del problema

def evaluate_spring(t):
    # Evalúa la función objetivo y las restricciones del resorte de comprsión t = [t1, t2, t3]
    t1, t2, t3 = t[0], t[1], t[2]

    # Función objetivo
    f = (t3 + 2) * t2 * (t1**2)

    # Restricciones (g <= 0)
    g1 = 1 - ( (t2**2) * t3 ) / (71785 * (t1**4))

    # Manejo seguro de división por cero o valores negativos en g2
    denom_g2 = 12566 * (t2 * (t1**3) - (t1**4))
    if denom_g2 == 0:
        g2 = np.inf
    else:
        g2 = (4 * (t2**2) * t1 * t2) / denom_g2 + 1 / (5108 * (t1**2))

    g3 = 1 - 140.45 / ((t2**3) * t3)
    g4 = (t1 + t2) / 1.5 - 1

    # Cálculo de la violación de restricciones phi(x)
    phi = max(0, g1)**2 + max(0, g2)**2 + max(0, g3)**2 + max(0, g4)**2

    return f, phi

# Límite de la variables
bounds = np.array([
    [0.05, 2.0],
    [0.25, 1.30],
    [2.0, 15.0]
])

# 2. Jerarquías estocásticas
def is_better(f_i, phi_i, f_j, phi_j, Pf):
    if (phi_i == 0 and phi_j == 0) or (np.random.rand() < Pf):
        return f_i < f_j
    else:
        return phi_i < phi_j

# 3. Algoritmo PSO adaptativo
def run_pso(pop_size, iterations, Pf):
    dim = len(bounds)

    # Inicialización
    positions = np.random.uniform(bounds[:, 0], bounds[:, 1], (pop_size, dim))
    velocities = np.random.uniform(-0.1, 0.1, (pop_size, dim))

    pbests = positions.copy()
    pbest_f = np.zeros(pop_size)
    pbest_phi = np.zeros(pop_size)

    for i in range(pop_size):
        pbest_f[i], pbest_phi[i] = evaluate_spring(positions[i])

    gbest = pbests[0].copy()
    gbest_f, gbest_phi = pbest_f[0], pbest_phi[0]

    # Encontrar el mejor global inicial
    for i in range(1, pop_size):
        if is_better(pbest_f[i], pbest_phi[i], gbest_f, gbest_phi, Pf):
            gbest = pbests[i].copy()
            gbest_f, gbest_phi = pbest_f[i], pbest_phi[i]

    # Parámetros adaptativos iniciales
    w = 0.9
    c1, c2 = 2.0, 2.0

    history_gbest = []

    for t in range(iterations):
        success_count = 0

        for i in range(pop_size):
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            velocities[i] = w * velocities[i] + c1 * r1 * (pbests[i] - positions[i]) + c2 * r2 * (gbest - positions[i])
            positions[i] = positions[i] + velocities[i]

            # Limitar posiciones
            positions[i] = np.clip(positions[i], bounds[:, 0], bounds[:, 1])

            f_curr, phi_curr = evaluate_spring(positions[i])

            # Actualizar pbest usando Stochastic Ranking
            if is_better(f_curr, phi_curr, pbest_f[i], pbest_phi[i], Pf):
                pbests[i] = positions[i].copy()
                pbest_f[i], pbest_phi[i] = f_curr, phi_curr
                success_count += 1

                # Actualizar gbest
                if is_better(pbest_f[i], pbest_phi[i], gbest_f, gbest_phi, Pf):
                    gbest = pbests[i].copy()
                    gbest_f, gbest_phi = pbest_f[i], pbest_phi[i]

        # Adaptación de parámetros en línea (basado en el éxito)
        success_rate = success_count / pop_size
        if success_rate > 0.5:
            w = max(0.4, w - 0.05)  # Mucho éxito -> Fomentar explotación
            c1 = max(1.0, c1 - 0.1)
            c2 = min(3.0, c2 + 0.1)
        else:
            w = min(0.9, w + 0.05)  # Poco éxito -> Fomentar exploración
            c1 = min(3.0, c1 + 0.1)
            c2 = max(1.0, c2 - 0.1)

        # Para la gráfica, si es infactible guardamos un valor penalizado (solo para visualización)
        history_gbest.append(gbest_f if gbest_phi == 0 else gbest_f + 100)

    return gbest, gbest_f, gbest_phi, history_gbest

# 4. Algoritmo Genético Básico (Comparación)
def run_ga(pop_size, iterations, Pf):
    dim = len(bounds)
    pop = np.random.uniform(bounds[:, 0], bounds[:, 1], (pop_size, dim))

    history_best = []

    for t in range(iterations):
        fitness = np.zeros(pop_size)
        phis = np.zeros(pop_size)

        for i in range(pop_size):
            fitness[i], phis[i] = evaluate_spring(pop[i])

        # Encontrar el mejor de la generación
        best_idx = 0
        for i in range(1, pop_size):
            if is_better(fitness[i], phis[i], fitness[best_idx], phis[best_idx], Pf):
                best_idx = i

        best_f = fitness[best_idx]
        best_phi = phis[best_idx]
        history_best.append(best_f if best_phi == 0 else best_f + 100)

        # Selección por torneo simple y cruza aritmética
        new_pop = np.zeros_like(pop)
        for i in range(pop_size):
            i1, i2 = np.random.choice(pop_size, 2, replace=False)
            parent1 = pop[i1] if is_better(fitness[i1], phis[i1], fitness[i2], phis[i2], Pf) else pop[i2]

            i3, i4 = np.random.choice(pop_size, 2, replace=False)
            parent2 = pop[i3] if is_better(fitness[i3], phis[i3], fitness[i4], phis[i4], Pf) else pop[i4]

            # Cruza
            alpha = np.random.rand()
            child = alpha * parent1 + (1 - alpha) * parent2

            # Mutación
            if np.random.rand() < 0.1:
                child += np.random.normal(0, 0.1, dim)
                child = np.clip(child, bounds[:, 0], bounds[:, 1])

            new_pop[i] = child
        pop = new_pop

    return history_best

# 5. EJecución y gráficas
if __name__ == '__main__':
    np.random.seed(42)
    pop_size = 30
    iterations = 100
    Pf = 0.45

    print("Ejecutando PSO adaptativo...")
    best_pos, best_f, best_phi, history_pso = run_pso(pop_size, iterations, Pf)
    print(f"Mejor función objetivo (PSO): {best_f:.4f} | Violación {best_phi:.4f}")

    print("Ejecutando GA básico...")
    history_ga = run_ga(pop_size, iterations, Pf)

    # Gráfica de convergencia comparativa.
    plt.figure(figsize=(10, 6))
    plt.plot(history_pso, label='PSO adaptativo', linewidth=2, color='blue')
    plt.plot(history_ga, label='GA básico', linewidth=2, color='red', linestyle='--')
    plt.title(f"Convergencia: Diseño de resorte (Pf = {Pf})")
    plt.xlabel("Iteraciones")
    plt.ylabel("Mejor valor encontrado (Penalizado si no es factible)")
    plt.legend()
    plt.grid(True)
    plt.show()