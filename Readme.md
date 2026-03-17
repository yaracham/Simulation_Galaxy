# N-Body Simulation – Parallel Computing (Numba & MPI)

## Project Overview

This project studies the performance of an N-body galaxy simulation using different parallelization techniques.

The system models a central black hole and thousands of stars interacting through gravity. To reduce computational cost, a Cartesian grid is used to approximate distant interactions. Particle trajectories are updated using a Verlet integration scheme.

The main objective is to identify performance bottlenecks and evaluate different strategies to accelerate the simulation.

---

## What is studied

The project focuses on three main aspects:

- Identifying the most expensive part of the algorithm  
- Parallelizing the computation using **Numba (multi-threading)**  
- Distributing the computation using **MPI (multi-process)**  

An additional study explores the **Barnes-Hut algorithm**, which reduces complexity from \( O(N^2) \) to \( O(N \log N) \).

---

## Key Results

### 1. Sequential analysis

- The **trajectory computation** is the dominant cost  
- The **rendering time is negligible**  

Conclusion: only the computation part is worth parallelizing

---

### 2. Numba parallelization (threads)

- Significant speedup achieved  
- Easy to implement (`parallel=True`, `prange`)  
- Best performance obtained with multi-threading  

Limitations:
- Speedup is not linear
- Memory access becomes a bottleneck

---

### 3. MPI parallelization (processes)

Two approaches were tested:

#### a) Separation of computation and display
- Process 0: rendering  
- Process 1: computation  

✔ Reduces interference between tasks

#### b) Full distributed computation
- Work split between processes  
- Use of ghost cells and data exchanges  

Observations:
- Communication overhead reduces performance
- Load imbalance between processes impacts efficiency

---

### 4. MPI + Numba

- Combines distributed and shared-memory parallelism  
- Performance depends on the balance between:
  - computation
  - communication
  - memory access

Increasing processes does not always improve performance

---

### 5. Barnes-Hut (theoretical study)

- Reduces complexity from \( O(N^2) \) to \( O(N \log N) \)  
- More scalable for large simulations  
- Requires tree-based data structures (quadtree)

---

## Conclusion

- **Numba alone** provides the best performance for this project (simple and efficient)
- **MPI adds overhead** and must be used carefully
- For large-scale problems, combining:
  - MPI  
  - and efficient algorithms (like Barnes-Hut)  
  is the most promising approach

---

## How to Run

```bash
python nbodies_grid_numba.py data/galaxy_5000 0.0015 15 15 1