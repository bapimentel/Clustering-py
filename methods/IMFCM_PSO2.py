import numpy as np
from methods.IMFCM import IMFCM


def IMFCM_PSO2(data, centers, parAlpha_range=(0.01, 100), n_particles=5, max_iter=10):
    def objective_function(parAlpha):
        return IMFCM(data, centers, 2.0, parAlpha)[0]  # Retorna apenas J


    # print("\nComecou IMFCM_PSO2")
    # Inicialização do PSO
    particles = np.random.uniform(*parAlpha_range, n_particles)
    velocities = np.random.uniform(-50, 50, n_particles)
    
    personal_best_positions = particles.copy()
    personal_best_scores = np.array([objective_function(p) for p in particles])

    best_idx = np.argmin(personal_best_scores)
    global_best_position = personal_best_positions[best_idx]
    global_best_score = personal_best_scores[best_idx]
    
    # print(f'J={global_best_score}, alpha={global_best_position}')

    # Parâmetros do PSO
    w, c1, c2 = 1, 2, 2  
    
    J = np.iinfo(np.int32).max

    # Loop de otimização do PSO
    for _ in range(max_iter):
        Jbefore = J
        r1, r2 = np.random.rand(2, n_particles)
        velocities = (w * velocities +
                      c1 * r1 * (personal_best_positions - particles) +
                      c2 * r2 * (global_best_position - particles))

        particles = np.clip(particles + velocities, *parAlpha_range)
        scores = np.array([objective_function(p) for p in particles])

        # Atualiza melhores pessoais e global
        improved = scores < personal_best_scores
        personal_best_scores[improved] = scores[improved]
        personal_best_positions[improved] = particles[improved]
        
        # print(particles)

        new_best_idx = np.argmin(personal_best_scores)
        if personal_best_scores[new_best_idx] < global_best_score:
            global_best_score = personal_best_scores[new_best_idx]
            global_best_position = personal_best_positions[new_best_idx]
            J = global_best_score
            # print(f'J={global_best_score}, alpha={global_best_position}')
            if abs(Jbefore - J) < 0.0001:
                break

    # Executa o IMFCM com o melhor parM encontrado
    J, L, memb, count, t, indices = IMFCM(data, centers, 2.0, global_best_position)
    return [J, L, memb, count, t, indices, global_best_position]
