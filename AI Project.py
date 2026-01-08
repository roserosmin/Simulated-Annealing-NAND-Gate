import math
import random
import matplotlib.pyplot as plot

# Define the boolean NAND gate for modeling a neuron function
def NAND_gate(x, y):
    if x == 1 and y == 1:
        return 0
    else:
        return 1

# Define the objective function to minimize the total error
def objective_function(Wx, Wy, Wb):
    energy_total = 0
    for x in [0, 1]:
        for y in [0, 1]:
            energy_total += (abs(NAND_gate(x, y) - sigmoid(Wx * x + Wy * y + Wb)))
    return energy_total

# Simulated Annealing function
def simulated_annealing(initial_temperature, max_iterations):
    current_weights = [0, 0, 0]
    current_energy = objective_function(*current_weights)
    
    optimal_weights = current_weights
    optimal_energy = current_energy
    
    temperatures = []
    delta_energies = []
    energies = []
    
    for iteration in range(max_iterations):
        # monotonically decreases the temperature
        temperature = initial_temperature / (1.2**iteration)
        
        new_weights = [current_weights[i] + random.randint(-2, 2) for i in range(3)]
        new_energy = objective_function(*new_weights)
        
        delta_energy = new_energy - current_energy
        
        if delta_energy > 0 or random.random() < math.exp(-delta_energy / temperature):
            current_weights= new_weights
            current_energy = new_energy
            
            if current_energy < optimal_energy:
                optimal_weights = current_weights
                optimal_energy = current_energy
        
        temperatures.append(temperature)
        delta_energies.append(delta_energy)
        energies.append(current_energy)
    
    return optimal_weights, optimal_energy, temperatures, delta_energies, energies

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

# Run Simulated Annealing to find optimal weights
optimal_weights, optimal_energy, temperatures, delta_energies, energies = simulated_annealing(initial_temperature=1.0, max_iterations=15)

print("Optimal Weights (Wx, Wy, Wb):", optimal_weights)
print("Optimal Energy:", optimal_energy)

# Plot temperature, delta E, and objective function over iterations
plot.figure(figsize=(12, 4))

plot.subplot(131)
plot.plot(range(len(temperatures)), temperatures)
plot.xlabel("Iterations")
plot.ylabel("Temperature")
plot.title("Temperature vs. Iterations")

plot.subplot(132)
plot.plot(range(len(delta_energies)), delta_energies)
plot.xlabel("Iterations")
plot.ylabel("Delta Energy")
plot.title("Delta Energy vs. Iterations")

plot.subplot(133)
plot.plot(range(len(energies)), energies)
plot.xlabel("Iterations")
plot.ylabel("Energy (Object Function)")
plot.title("Objective Function vs. Iterations")

plot.tight_layout()
plot.show()