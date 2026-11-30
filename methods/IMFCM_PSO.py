# IMFCM with the fuzzifier m chosen by particle swarm optimization (PSO).
# Each particle is a value of m; the swarm minimizes J(m) * m, and the final
# result is the IMFCM run with the best m found (returned at position 6).

import numpy as np
from .IMFCM import IMFCM


def IMFCM_PSO(data, centers, parM_range=(1.1, 3.0), n_particles=5, max_iter=10):
    def objective_function(parM):
        return IMFCM(data, centers, parM)[0] * parM  # J only (times m)

    # PSO initialization
    particles = np.random.uniform(*parM_range, n_particles)
    velocities = np.random.uniform(-1, 1, n_particles)

    personal_best_positions = particles.copy()
    personal_best_scores = np.array([objective_function(p) for p in particles])

    best_idx = np.argmin(personal_best_scores)
    global_best_position = personal_best_positions[best_idx]
    global_best_score = personal_best_scores[best_idx]

    w, c1, c2 = 0.1, 2, 0.1

    J = np.iinfo(np.int32).max

    for _ in range(max_iter):
        Jbefore = J
        r1, r2 = np.random.rand(2, n_particles)
        velocities = (w * velocities +
                      c1 * r1 * (personal_best_positions - particles) +
                      c2 * r2 * (global_best_position - particles))

        particles = np.clip(particles + velocities, *parM_range)
        scores = np.array([objective_function(p) for p in particles])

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

    J, L, memb, count, t, indices = IMFCM(data, centers, global_best_position)
    return [J * global_best_position, L, memb, count, t, indices, global_best_position]


def update_prototypes(data, memberships, parM):
    nVar = data.shape[1]
    nProt = memberships[0].shape[1]
    P = np.zeros((nProt, nVar))
    for i in range(nVar):
        membership = memberships[i]
        weighted_memberships = membership ** parM
        numerator = np.sum(data[:, i, np.newaxis] * weighted_memberships, axis=0)
        denominator = np.sum(weighted_memberships, axis=0)
        P[:, i] = numerator / denominator
    return P
