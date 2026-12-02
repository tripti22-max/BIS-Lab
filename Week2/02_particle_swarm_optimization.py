import random

# Particle Swarm Optimization for f(x, y) = x^2 + y^2
def objective_function(position):
    x, y = position
    return x**2 + y**2

NUM_PARTICLES = 30
MAX_ITERATIONS = 100
W = 0.5
C1 = 1.5
C2 = 1.5
MIN_X = -10
MAX_X = 10

particles = []
for _ in range(NUM_PARTICLES):
    position = [random.uniform(MIN_X, MAX_X),
                random.uniform(MIN_X, MAX_X)]
    velocity = [random.uniform(-1, 1), random.uniform(-1, 1)]
    particles.append({
        "position": position,
        "velocity": velocity,
        "best_position": position[:],
        "best_fitness": objective_function(position)
    })

global_best_particle = min(particles, key=lambda p: p["best_fitness"])
global_best_position = global_best_particle["best_position"][:]
global_best_fitness = global_best_particle["best_fitness"]

for iteration in range(MAX_ITERATIONS):
    for particle in particles:
        position = particle["position"]
        velocity = particle["velocity"]

        for d in range(2):
            r1 = random.random()
            r2 = random.random()
            velocity[d] = (
                W * velocity[d]
                + C1 * r1 * (particle["best_position"][d] - position[d])
                + C2 * r2 * (global_best_position[d] - position[d])
            )
            position[d] += velocity[d]
            position[d] = max(MIN_X, min(MAX_X, position[d]))

        fitness = objective_function(position)
        if fitness < particle["best_fitness"]:
            particle["best_fitness"] = fitness
            particle["best_position"] = position[:]

        if fitness < global_best_fitness:
            global_best_fitness = fitness
            global_best_position = position[:]

    print("Iteration:", iteration + 1,
          "Best Value:", round(global_best_fitness, 8))

print("\\n--- PSO OPTIMIZATION RESULT ---")
print("Best Position (x, y):", global_best_position)
print("Minimum Function Value:", global_best_fitness)
