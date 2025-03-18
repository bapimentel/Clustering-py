import numpy as np
from methods.IMFCM import IMFCM

# def IMFCM_PSO(data, centers, parM_range=(1.1, 3.0), n_particles=5, max_iter=10):
#     def objective_function(parM):
#         result = IMFCM(data, centers, parM)
#         return result[0]  # Return the criterion value J

#     # PSO initialization
#     particles = np.random.uniform(parM_range[0], parM_range[1], n_particles)
#     velocities = np.random.uniform(-1, 1, n_particles)
#     personal_best_positions = particles.copy()
#     personal_best_scores = np.array([objective_function(p) for p in particles])
#     global_best_position = personal_best_positions[np.argmin(personal_best_scores)]
#     global_best_score = np.min(personal_best_scores)

#     # PSO parameters
#     w = 0.5  # Inertia weight
#     c1 = 0.5  # Cognitive parameter
#     c2 = 0.5  # Social parameter

#     # PSO optimization loop
#     for iteration in range(max_iter):
#         for i in range(n_particles):
#             # Update velocity
#             r1, r2 = np.random.rand(2)
#             velocities[i] = (w * velocities[i] +
#                              c1 * r1 * (personal_best_positions[i] - particles[i]) +
#                              c2 * r2 * (global_best_position - particles[i]))

#             # Update position
#             particles[i] += velocities[i]
#             particles[i] = np.clip(particles[i], parM_range[0], parM_range[1])

#             # Evaluate new position
#             score = objective_function(particles[i])

#             # Update personal best
#             if score < personal_best_scores[i]:
#                 personal_best_scores[i] = score
#                 personal_best_positions[i] = particles[i]

#             # Update global best
#             if score < global_best_score:
#                 global_best_score = score
#                 global_best_position = particles[i]
#                 print(f'J={global_best_score}, m={global_best_position}')

#     # Run IMFCM with the best parM found by PSO
#     best_parM = global_best_position
#     result = IMFCM(data, centers, best_parM)
#     J, L, memb, count, _, indices = result

#     # Return the best prototype, membership, and parM
#     # P = update_prototypes(data, memb, best_parM)

#     result = [J, L, memb, count, 0, indices]
    
#     return result



def IMFCM_PSO(data, centers, parM_range=(1.1, 3.0), n_particles=5, max_iter=10):
    def objective_function(parM):
        return IMFCM(data, centers, parM)[0]*parM  # Retorna apenas J

    # Inicialização do PSO
    particles = np.random.uniform(*parM_range, n_particles)
    velocities = np.random.uniform(-1, 1, n_particles)
    
    personal_best_positions = particles.copy()
    personal_best_scores = np.array([objective_function(p) for p in particles])

    best_idx = np.argmin(personal_best_scores)
    global_best_position = personal_best_positions[best_idx]
    global_best_score = personal_best_scores[best_idx]

    # Parâmetros do PSO
    w, c1, c2 = 0.1, 2, 0.1  
    
    J = np.iinfo(np.int32).max

    # Loop de otimização do PSO
    for _ in range(max_iter):
        Jbefore = J
        r1, r2 = np.random.rand(2, n_particles)
        velocities = (w * velocities +
                      c1 * r1 * (personal_best_positions - particles) +
                      c2 * r2 * (global_best_position - particles))

        particles = np.clip(particles + velocities, *parM_range)
        scores = np.array([objective_function(p) for p in particles])

        # Atualiza melhores pessoais e global
        improved = scores < personal_best_scores
        personal_best_scores[improved] = scores[improved]
        personal_best_positions[improved] = particles[improved]

        new_best_idx = np.argmin(personal_best_scores)
        if personal_best_scores[new_best_idx] < global_best_score:
            global_best_score = personal_best_scores[new_best_idx]
            global_best_position = personal_best_positions[new_best_idx]
            J = global_best_score
            print(f'J={global_best_score}, m={global_best_position}')
            if abs(Jbefore - J) < 0.0001:
                break

    # Executa o IMFCM com o melhor parM encontrado
    J, L, memb, count, t, indices = IMFCM(data, centers, global_best_position)
    return [J*global_best_position, L, memb, count, t, indices, global_best_position]


def update_prototypes(data, memberships, parM):
    nObj = data.shape[0]
    nVar = data.shape[1]
    nProt = memberships[0].shape[1]
    P = np.zeros((nProt, nVar))
    
    for i in range(nVar):
        for k in range(nProt):
            s = 0
            ss = 0
            for j in range(nObj):
                delta = memberships[i][j, k] ** (parM + 0.0)
                obj = data[j, i]
                s += delta * obj
                ss += delta
            s = s / ss
            P[k, i] = s
    return P


