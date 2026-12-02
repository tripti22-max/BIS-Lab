import random
import math

NUM_WOLVES = 30
MAX_ITERATIONS = 500
DIMENSIONS = 10
LOWER_BOUND = -10
UPPER_BOUND = 10
CR_HIGH = 0.12
CR_LOW = 0.02
STAGNATION_LIMIT = 10
SIGMA = 0.02
random.seed(42)

def fitness(position):
    return sum(x * x for x in position)

def boundary(position):
    return [max(LOWER_BOUND, min(UPPER_BOUND, x)) for x in position]

def initialize_population():
    population = [
        [random.uniform(LOWER_BOUND, UPPER_BOUND)
         for _ in range(DIMENSIONS)]
        for _ in range(NUM_WOLVES)
    ]
    opposite = [
        [LOWER_BOUND + UPPER_BOUND - x for x in wolf]
        for wolf in population
    ]
    combined = population + opposite
    combined.sort(key=fitness)
    return combined[:NUM_WOLVES]

def CP_GWO():
    population = initialize_population()
    stagnation = [0] * NUM_WOLVES
    best_fitness_history = []

    for iteration in range(MAX_ITERATIONS):
        population.sort(key=fitness)
        alpha = population[0][:]
        beta = population[1][:]
        delta = population[2][:]

        a = 2 * math.cos(math.pi * iteration / (2 * MAX_ITERATIONS))
        CR = CR_HIGH - (CR_HIGH - CR_LOW) * iteration / MAX_ITERATIONS
        p = iteration / MAX_ITERATIONS
        w_alpha, w_beta, w_delta = (1 + p) / 3, 1 / 3, (1 - p) / 3
        new_population = []

        for i in range(NUM_WOLVES):
            current = population[i][:]
            old_fitness = fitness(current)
            candidates = []

            for leader in [alpha, beta, delta]:
                candidate = []
                for j in range(DIMENSIONS):
                    r1, r2 = random.random(), random.random()
                    A, C = 2 * a * r1 - a, 2 * r2
                    D = abs(C * leader[j] - current[j])
                    candidate.append(leader[j] - A * D)
                candidates.append(candidate)

            updated = [
                w_alpha * candidates[0][j]
                + w_beta * candidates[1][j]
                + w_delta * candidates[2][j]
                for j in range(DIMENSIONS)
            ]
            updated = boundary(updated)
            new_position = current[:]
            random_dimension = random.randrange(DIMENSIONS)

            for j in range(DIMENSIONS):
                if random.random() < CR or j == random_dimension:
                    new_position[j] = updated[j]

            new_position = boundary(new_position)
            if fitness(new_position) < old_fitness:
                new_population.append(new_position)
                stagnation[i] = 0
            else:
                new_population.append(current)
                stagnation[i] += 1

        population = new_population
        population.sort(key=fitness)
        elites = [alpha[:], beta[:], delta[:]]
        for k in range(3):
            if fitness(elites[k]) < fitness(population[-(k + 1)]):
                population[-(k + 1)] = elites[k][:]
        population.sort(key=fitness)
        alpha = population[0][:]

        for i in range(NUM_WOLVES):
            if stagnation[i] >= STAGNATION_LIMIT:
                current = population[i][:]
                eta = random.uniform(0.1, 0.5)
                perturbed = []
                for j in range(DIMENSIONS):
                    noise = random.gauss(
                        0, SIGMA * (UPPER_BOUND - LOWER_BOUND)
                    )
                    perturbed.append(
                        current[j] + eta * (alpha[j] - current[j]) + noise
                    )
                perturbed = boundary(perturbed)
                if fitness(perturbed) < fitness(current):
                    population[i] = perturbed
                stagnation[i] = 0

        population.sort(key=fitness)
        best_value = fitness(population[0])
        best_fitness_history.append(best_value)
        if (iteration + 1) % 10 == 0:
            print("Iteration:", iteration + 1,
                  "| Best Fitness:", round(best_value, 8))

    population.sort(key=fitness)
    best_position = population[0]
    best_value = fitness(best_position)
    print("\\n========== FINAL RESULT ==========\\nBest Position:")
    for x in best_position:
        print(round(x, 6), end=" ")
    print("\\nMinimum Fitness:", best_value)
    return best_position, best_value, best_fitness_history

if __name__ == "__main__":
    CP_GWO()
