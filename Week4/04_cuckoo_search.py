import math
import random

# FDA-MIMO Frequency Offset Optimization using Cuckoo Search
N = 30
NP = 20
MAX_ITER = 20
PA = 0.25
F_MIN = 0.0
F_MAX = 3000.0
C = 3.0e8
F0 = 10.0e9
D = C / (2.0 * F0)
R0 = 100000.0
THETA0 = 0.0
TP = 0.1e-3
BETA = 1.5
ALPHA = 0.01

TIME_SAMPLES = [TP * i / 10.0 for i in range(11)]
RANGE_SAMPLES = [50000.0 + i * 100000.0 / 30.0 for i in range(31)]
ANGLE_SAMPLES = [-90.0 + i * 180.0 / 36.0 for i in range(37)]
RANGE_GUARD = 5000.0
ANGLE_GUARD = 5.0
random.seed(42)

def array_factor(offsets, t, r, theta):
    theta_rad = math.radians(theta)
    theta0_rad = math.radians(THETA0)
    total_real = 0.0
    total_imag = 0.0
    for n in range(N):
        frequency = F0 + offsets[n]
        propagation = (
            (r - R0) - n * D *
            (math.sin(theta_rad) - math.sin(theta0_rad))
        ) / C
        phase = 2.0 * math.pi * frequency * (t - propagation)
        total_real += math.cos(phase)
        total_imag += math.sin(phase)
    return total_real, total_imag

def array_power(offsets, t, r, theta):
    real, imag = array_factor(offsets, t, r, theta)
    return real * real + imag * imag

def objective(offsets):
    sidelobe_energy = 0.0
    sample_count = 0
    for t in TIME_SAMPLES:
        for r in RANGE_SAMPLES:
            for theta in ANGLE_SAMPLES:
                is_target_region = (
                    abs(r - R0) <= RANGE_GUARD
                    and abs(theta - THETA0) <= ANGLE_GUARD
                )
                if is_target_region:
                    continue
                power = array_power(offsets, t, r, theta)
                sidelobe_energy += power / (N * N)
                sample_count += 1
    if sample_count == 0:
        return float("inf")
    return sidelobe_energy / sample_count

def levy_flight():
    numerator = (
        math.gamma(1.0 + BETA) *
        math.sin(math.pi * BETA / 2.0)
    )
    denominator = (
        math.gamma((1.0 + BETA) / 2.0) *
        BETA * (2.0 ** ((BETA - 1.0) / 2.0))
    )
    sigma_u = (numerator / denominator) ** (1.0 / BETA)
    u = random.gauss(0.0, sigma_u)
    v = random.gauss(0.0, 1.0)
    v = v if abs(v) > 1e-12 else 1e-12
    return u / (abs(v) ** (1.0 / BETA))

def enforce_bounds(nest):
    return [max(F_MIN, min(F_MAX, value)) for value in nest]

def initialize_nests():
    return [
        [random.uniform(F_MIN, F_MAX) for _ in range(N)]
        for _ in range(NP)
    ]

def cuckoo_search():
    nests = initialize_nests()
    fitness = [objective(nest) for nest in nests]
    best_index = min(range(NP), key=lambda i: fitness[i])
    best_nest = nests[best_index][:]
    best_fitness = fitness[best_index]

    print("=" * 60)
    print("FDA-MIMO CUCKOO SEARCH OPTIMIZATION")
    print("=" * 60)
    print("Initial best fitness:", best_fitness)

    for iteration in range(1, MAX_ITER + 1):
        # Step A: Generate new solutions using Levy flights
        for i in range(NP):
            step = levy_flight()
            candidate = [
                nests[i][j] + ALPHA * step *
                (nests[i][j] - best_nest[j])
                for j in range(N)
            ]
            candidate = enforce_bounds(candidate)
            candidate_fitness = objective(candidate)
            chosen_nest = random.randrange(NP)
            if candidate_fitness < fitness[chosen_nest]:
                nests[chosen_nest] = candidate[:]
                fitness[chosen_nest] = candidate_fitness

        # Step B: Discover nests and replace some solutions
        for i in range(NP):
            if random.random() < PA:
                choices = [k for k in range(NP) if k != i]
                m1, m2 = random.sample(choices, 2)
                r = random.random()
                candidate = []
                for j in range(N):
                    if random.random() > PA:
                        value = nests[i][j] + r * (
                            nests[m1][j] - nests[m2][j]
                        )
                    else:
                        value = nests[i][j]
                    candidate.append(value)
                candidate = enforce_bounds(candidate)
                candidate_fitness = objective(candidate)
                if candidate_fitness < fitness[i]:
                    nests[i] = candidate[:]
                    fitness[i] = candidate_fitness

        # Step C: Update global best
        current_best_index = min(range(NP), key=lambda i: fitness[i])
        if fitness[current_best_index] < best_fitness:
            best_fitness = fitness[current_best_index]
            best_nest = nests[current_best_index][:]
        print("Iteration:", iteration,
              "| Best fitness:", format(best_fitness, ".10f"))

    return best_nest, best_fitness

def main():
    best_offsets, best_fitness = cuckoo_search()
    print("\\n" + "=" * 60)
    print("FINAL OPTIMIZATION RESULTS")
    print("=" * 60)
    print("Best fitness:", format(best_fitness, ".12f"))
    print("\\nOptimized frequency offsets:")
    for i, offset in enumerate(best_offsets):
        print("Element", i + 1, ":", format(offset, ".6f"), "Hz")
    print("\\nFrequency offsets in kHz:")
    for i, offset in enumerate(best_offsets):
        print("Element", i + 1, ":", format(offset / 1000.0, ".6f"), "kHz")
    print("\\nOptimization completed.")

if __name__ == "__main__":
    main()
