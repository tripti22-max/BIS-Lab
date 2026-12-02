import random
import math

# Ant Colony Optimization for the Traveling Salesman Problem
cities = [(0, 0), (2, 3), (5, 2), (6, 6), (8, 3)]
NUM_CITIES = len(cities)

def distance(city1, city2):
    x1, y1 = cities[city1]
    x2, y2 = cities[city2]
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

distances = [
    [distance(i, j) if i != j else 0 for j in range(NUM_CITIES)]
    for i in range(NUM_CITIES)
]

NUM_ANTS = 10
NUM_ITERATIONS = 50
ALPHA = 1.0
BETA = 2.0
RHO = 0.5
INITIAL_PHEROMONE = 1.0
Q = 100.0

pheromone = [
    [INITIAL_PHEROMONE for _ in range(NUM_CITIES)]
    for _ in range(NUM_CITIES)
]

def choose_next_city(current_city, unvisited):
    probabilities = []
    for city in unvisited:
        pheromone_value = pheromone[current_city][city] ** ALPHA
        heuristic_value = (1.0 / distances[current_city][city]) ** BETA
        probabilities.append(pheromone_value * heuristic_value)
    total = sum(probabilities)
    probabilities = [p / total for p in probabilities]
    return random.choices(unvisited, weights=probabilities, k=1)[0]

def construct_route():
    start = random.randrange(NUM_CITIES)
    route = [start]
    unvisited = set(range(NUM_CITIES))
    unvisited.remove(start)
    while unvisited:
        next_city = choose_next_city(route[-1], list(unvisited))
        route.append(next_city)
        unvisited.remove(next_city)
    return route

def route_length(route):
    total_distance = 0
    for i in range(len(route)):
        current_city = route[i]
        next_city = route[(i + 1) % len(route)]
        total_distance += distances[current_city][next_city]
    return total_distance

def update_pheromones(routes):
    for i in range(NUM_CITIES):
        for j in range(NUM_CITIES):
            pheromone[i][j] *= (1 - RHO)
    for route in routes:
        length = route_length(route)
        deposit = Q / length
        for i in range(len(route)):
            a = route[i]
            b = route[(i + 1) % len(route)]
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

best_route = None
best_distance = float("inf")

for iteration in range(NUM_ITERATIONS):
    routes = []
    for _ in range(NUM_ANTS):
        route = construct_route()
        routes.append(route)
        length = route_length(route)
        if length < best_distance:
            best_distance = length
            best_route = route[:]
    update_pheromones(routes)
    print("Iteration:", iteration + 1,
          "Best Distance:", round(best_distance, 4))

print("\\n--- ACO RESULT ---")
print("Best Route:", [city + 1 for city in best_route])
print("Shortest Distance:", round(best_distance, 4))
print("Return to Starting City:", best_route[0] + 1)
