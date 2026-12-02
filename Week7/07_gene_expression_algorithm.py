import random
import math

# Dynamic Gene Expression Programming for Symbolic Regression
POPULATION_SIZE = 100
GENERATIONS = 200
HEAD_LENGTH = 6
TAIL_LENGTH = HEAD_LENGTH + 1
CHROMOSOME_LENGTH = HEAD_LENGTH + TAIL_LENGTH
MIN_MUTATION, MAX_MUTATION = 0.02, 0.30
MIN_REGENERATION, MAX_REGENERATION = 0.05, 0.30
random.seed(42)

FUNCTIONS = ["+", "-", "*", "/"]
TERMINALS = ["x", "1", "2", "3"]
DATA = [(i / 2, (i / 2)**2 + i / 2 + 1) for i in range(-10, 11)]

def random_gene():
    return (
        [random.choice(FUNCTIONS + TERMINALS) for _ in range(HEAD_LENGTH)]
        + [random.choice(TERMINALS) for _ in range(TAIL_LENGTH)]
    )

def create_population():
    return [random_gene() for _ in range(POPULATION_SIZE)]

def build_expression(gene):
    index = [0]
    def build():
        if index[0] >= len(gene):
            return ("0",)
        token = gene[index[0]]
        index[0] += 1
        if token in FUNCTIONS:
            return (token, build(), build())
        return (token,)
    return build()

def evaluate_tree(tree, x):
    token = tree[0]
    if token == "x":
        return x
    if token in ["1", "2", "3"]:
        return float(token)
    a = evaluate_tree(tree[1], x)
    b = evaluate_tree(tree[2], x)
    if token == "+":
        return a + b
    if token == "-":
        return a - b
    if token == "*":
        return a * b
    if token == "/":
        return a if abs(b) < 0.000001 else a / b
    return 0

def safe_evaluate(gene, x):
    try:
        value = evaluate_tree(build_expression(gene), x)
        if not math.isfinite(value):
            return 1e10
        return max(-1e10, min(1e10, value))
    except (ArithmeticError, RecursionError, OverflowError):
        return 1e10

def calculate_error(gene):
    total_error = sum(
        (actual - safe_evaluate(gene, x))**2 for x, actual in DATA
    )
    rmse = math.sqrt(total_error / len(DATA))
    return rmse if math.isfinite(rmse) else 1e10

def fitness(gene):
    return 1 / (1 + calculate_error(gene))

def fitness_coefficient(population):
    values = [fitness(gene) for gene in population]
    average = sum(values) / len(values)
    maximum = max(values)
    return 0 if maximum == 0 else average / maximum

def select_parent(population):
    return max(random.sample(population, 3), key=fitness)

def adaptive_regeneration(population, generation, coefficient):
    progress = generation / GENERATIONS
    regeneration_rate = (
        MAX_REGENERATION
        - progress * (MAX_REGENERATION - MIN_REGENERATION)
    )
    regeneration_rate += max(0, 0.5 - coefficient) * 0.2
    regeneration_rate = min(
        MAX_REGENERATION, max(MIN_REGENERATION, regeneration_rate)
    )
    number_new = int(POPULATION_SIZE * regeneration_rate)
    population.sort(key=fitness, reverse=True)
    survivors = population[:POPULATION_SIZE - number_new]
    return survivors + [random_gene() for _ in range(number_new)]

def dynamic_mutation_rate(current_coefficient, previous_coefficient,
                          current_rate):
    if previous_coefficient is None:
        return MAX_MUTATION
    if current_coefficient > previous_coefficient:
        return MIN_MUTATION
    elif current_coefficient == previous_coefficient:
        return current_rate
    return min(MAX_MUTATION, current_rate * 1.5)

def mutate(gene, mutation_rate):
    child = gene[:]
    for i in range(CHROMOSOME_LENGTH):
        if random.random() < mutation_rate:
            if i < HEAD_LENGTH:
                child[i] = random.choice(FUNCTIONS + TERMINALS)
            else:
                child[i] = random.choice(TERMINALS)
    return child

def recombination(parent1, parent2):
    point = random.randint(1, CHROMOSOME_LENGTH - 1)
    return parent1[:point] + parent2[point:]

population = create_population()
best_gene = None
best_error = float("inf")
previous_coefficient = None
mutation_rate = MAX_MUTATION

print("DYNAMIC GENE EXPRESSION PROGRAMMING")
print("Symbolic Regression")
print("-----------------------------------")

for generation in range(1, GENERATIONS + 1):
    for gene in population:
        error = calculate_error(gene)
        if error < best_error:
            best_error = error
            best_gene = gene[:]

    current_coefficient = fitness_coefficient(population)
    population = adaptive_regeneration(
        population, generation, current_coefficient
    )
    mutation_rate = dynamic_mutation_rate(
        current_coefficient, previous_coefficient, mutation_rate
    )

    new_population = [best_gene[:]]
    while len(new_population) < POPULATION_SIZE:
        parent1 = select_parent(population)
        parent2 = select_parent(population)
        child = mutate(recombination(parent1, parent2), mutation_rate)
        new_population.append(child)

    population = new_population
    previous_coefficient = current_coefficient

    if generation % 10 == 0:
        print(
            "Generation:", generation,
            "| Best Error:", round(best_error, 6),
            "| Mutation Rate:", round(mutation_rate, 4)
        )

print("\\nFINAL RESULT")
print("-----------------------------------")
print("Best Chromosome:")
print(best_gene)
print("Minimum RMSE:", best_error)
print("\\nPredicted vs Actual Values")
for x, actual in DATA[::4]:
    predicted = safe_evaluate(best_gene, x)
    print("x =", x, "| Actual =", round(actual, 3),
          "| Predicted =", round(predicted, 3))
