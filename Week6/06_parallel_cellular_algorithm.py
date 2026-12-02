import random
import math

# Generalized Cellular Automata for the Traveling Salesman Problem
NUM_CITIES = 6
GRID_SIZE = 4
MAX_ITERATIONS = 100
MUTATION_RATE = 0.3
random.seed(42)

cities = [(0, 0), (2, 3), (5, 2), (6, 6), (8, 3), (3, 7)]

def distance(city1, city2):
    x1, y1 = cities[city1]
    x2, y2 = cities[city2]
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def fitness(route):
    total = 0
    for i in range(NUM_CITIES):
        total += distance(route[i], route[(i + 1) % NUM_CITIES])
    return total

def create_population():
    population = []
    for _ in range(GRID_SIZE):
        row = []
        for _ in range(GRID_SIZE):
            route = list(range(NUM_CITIES))
            random.shuffle(route)
            row.append(route)
        population.append(row)
    return population

def get_neighbours(population, i, j):
    positions = [
        ((i - 1) % GRID_SIZE, j),
        ((i + 1) % GRID_SIZE, j),
        (i, (j - 1) % GRID_SIZE),
        (i, (j + 1) % GRID_SIZE)
    ]
    return [population[x][y] for x, y in positions]

def crossover(parent1, parent2):
    start = random.randint(0, NUM_CITIES - 2)
    end = random.randint(start + 1, NUM_CITIES - 1)
    child = [-1] * NUM_CITIES
    child[start:end + 1] = parent1[start:end + 1]
    remaining = [city for city in parent2 if city not in child]
    index = 0
    for i in range(NUM_CITIES):
        if child[i] == -1:
            child[i] = remaining[index]
            index += 1
    return child

def mutation(route):
    route = route[:]
    if random.random() < MUTATION_RATE:
        i, j = random.sample(range(NUM_CITIES), 2)
        route[i], route[j] = route[j], route[i]
    return route

def update_population(population):
    new_population = [[route[:] for route in row] for row in population]
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            neighbours = get_neighbours(population, i, j)
            best_neighbour = min(neighbours, key=fitness)
            current = population[i][j]
            child = mutation(crossover(current, best_neighbour))
            if fitness(child) < fitness(current):
                new_population[i][j] = child
    return new_population

def build_pyramid(population):
    pyramid = [population]
    current_level = population
    while len(current_level) > 1:
        size = len(current_level)
        next_level = []
        for i in range(0, size, 2):
            row = []
            for j in range(0, size, 2):
                group = [
                    current_level[i][j],
                    current_level[i][j + 1],
                    current_level[i + 1][j],
                    current_level[i + 1][j + 1]
                ]
                best_cell = min(group, key=fitness)
                row.append(best_cell[:])
            next_level.append(row)
        current_level = next_level
        pyramid.append(current_level)
    return pyramid

population = create_population()
best_route = None
best_distance = float("inf")

print("GENERALIZED CELLULAR AUTOMATA")
print("Travelling Salesman Problem")
print("--------------------------------")

for iteration in range(1, MAX_ITERATIONS + 1):
    population = update_population(population)
    pyramid = build_pyramid(population)
    for level in pyramid:
        for row in level:
            for route in row:
                current_distance = fitness(route)
                if current_distance < best_distance:
                    best_distance = current_distance
                    best_route = route[:]
    if iteration % 10 == 0:
        print("Iteration:", iteration,
              "| Best Distance:", round(best_distance, 4))

print("\\nFinal Best Route:")
print(" -> ".join(str(city + 1) for city in best_route),
      "->", best_route[0] + 1)
print("\\nMinimum Distance:", round(best_distance, 4))
