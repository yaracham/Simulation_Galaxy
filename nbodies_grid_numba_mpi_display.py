# Simulation d'une galaxie à n corps avec grille spatiale.
# Version MPI : séparation affichage / calcul
# - rang 0 : affichage
# - rang 1 : calcul
# Le calcul reste parallélisé avec Numba sur la boucle des corps.

import numpy as np
import visualizer3d
import sys
from mpi4py import MPI
from numba import njit, prange

# Unités:
# - Distance: année-lumière (ly)
# - Masse: masse solaire (M_sun)
# - Vitesse: année-lumière par an (ly/an)
# - Temps: année

# Constante gravitationnelle en unités [ly^3 / (M_sun * an^2)]
G = 1.560339e-13


def generate_star_color(mass: float) -> tuple[int, int, int]:
    """
    Génère une couleur pour une étoile en fonction de sa masse.
    """
    if mass > 5.0:
        return (150, 180, 255)
    elif mass > 2.0:
        return (255, 255, 255)
    elif mass >= 1.0:
        return (255, 255, 200)
    else:
        return (255, 150, 100)


@njit
def update_stars_in_grid(
    cell_start_indices: np.ndarray,
    body_indices: np.ndarray,
    cell_masses: np.ndarray,
    cell_com_positions: np.ndarray,
    masses: np.ndarray,
    positions: np.ndarray,
    grid_min: np.ndarray,
    grid_max: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray
):
    n_bodies = positions.shape[0]

    cell_start_indices.fill(-1)

    cell_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)

    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]
        cell_counts[morse_idx] += 1

    running_index = 0
    for i in range(len(cell_counts)):
        cell_start_indices[i] = running_index
        running_index += cell_counts[i]
    cell_start_indices[len(cell_counts)] = running_index

    current_counts = np.zeros(shape=(np.prod(n_cells),), dtype=np.int64)

    for ibody in range(n_bodies):
        cell_idx = np.floor((positions[ibody] - grid_min) / cell_size).astype(np.int64)
        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0
        morse_idx = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]
        index_in_cell = cell_start_indices[morse_idx] + current_counts[morse_idx]
        body_indices[index_in_cell] = ibody
        current_counts[morse_idx] += 1

    for i in range(len(cell_counts)):
        cell_mass = 0.0
        com_position = np.zeros(3, dtype=np.float32)
        start_idx = cell_start_indices[i]
        end_idx = cell_start_indices[i + 1]

        for j in range(start_idx, end_idx):
            ibody = body_indices[j]
            m = masses[ibody]
            cell_mass += m
            com_position += positions[ibody] * m

        if cell_mass > 0.0:
            com_position /= cell_mass

        cell_masses[i] = cell_mass
        cell_com_positions[i] = com_position


@njit(parallel=True)
def compute_acceleration(
    positions: np.ndarray,
    masses: np.ndarray,
    cell_start_indices: np.ndarray,
    body_indices: np.ndarray,
    cell_masses: np.ndarray,
    cell_com_positions: np.ndarray,
    grid_min: np.ndarray,
    grid_max: np.ndarray,
    cell_size: np.ndarray,
    n_cells: np.ndarray
):
    n_bodies = positions.shape[0]
    a = np.zeros_like(positions)

    for ibody in prange(n_bodies):
        pos = positions[ibody]
        cell_idx = np.floor((pos - grid_min) / cell_size).astype(np.int64)

        for i in range(3):
            if cell_idx[i] >= n_cells[i]:
                cell_idx[i] = n_cells[i] - 1
            elif cell_idx[i] < 0:
                cell_idx[i] = 0

        for ix in range(n_cells[0]):
            for iy in range(n_cells[1]):
                for iz in range(n_cells[2]):
                    morse_idx = ix + iy * n_cells[0] + iz * n_cells[0] * n_cells[1]

                    if (abs(ix - cell_idx[0]) > 2) or (abs(iy - cell_idx[1]) > 2) or (abs(iz - cell_idx[2]) > 2):
                        cell_com = cell_com_positions[morse_idx]
                        cell_mass = cell_masses[morse_idx]
                        if cell_mass > 0.0:
                            direction = cell_com - pos
                            distance = np.sqrt(direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2)
                            if distance > 1.0e-10:
                                inv_dist3 = 1.0 / (distance ** 3)
                                a[ibody, :] += G * direction[:] * inv_dist3 * cell_mass
                    else:
                        start_idx = cell_start_indices[morse_idx]
                        end_idx = cell_start_indices[morse_idx + 1]
                        for j in range(start_idx, end_idx):
                            jbody = body_indices[j]
                            if jbody != ibody:
                                direction = positions[jbody] - pos
                                distance = np.sqrt(direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2)
                                if distance > 1.0e-10:
                                    inv_dist3 = 1.0 / (distance ** 3)
                                    a[ibody, :] += G * direction[:] * inv_dist3 * masses[jbody]
    return a


class SpatialGrid:
    def __init__(self, positions: np.ndarray, nb_cells_per_dim: tuple[int, int, int]):
        self.min_bounds = np.min(positions, axis=0) - 1.0e-6
        self.max_bounds = np.max(positions, axis=0) + 1.0e-6
        self.n_cells = np.array(nb_cells_per_dim)
        self.cell_size = (self.max_bounds - self.min_bounds) / self.n_cells

        self.cell_start_indices = np.full(np.prod(self.n_cells) + 1, -1, dtype=np.int64)
        self.body_indices = np.empty(shape=(positions.shape[0],), dtype=np.int64)
        self.cell_masses = np.zeros(shape=(np.prod(self.n_cells),), dtype=np.float32)
        self.cell_com_positions = np.zeros(shape=(np.prod(self.n_cells), 3), dtype=np.float32)

    def update_bounds(self, positions: np.ndarray):
        self.min_bounds = np.min(positions, axis=0) - 1.0e-6
        self.max_bounds = np.max(positions, axis=0) + 1.0e-6
        self.cell_size = (self.max_bounds - self.min_bounds) / self.n_cells

    def update(self, positions: np.ndarray, masses: np.ndarray):
        update_stars_in_grid(
            self.cell_start_indices,
            self.body_indices,
            self.cell_masses,
            self.cell_com_positions,
            masses,
            positions,
            self.min_bounds,
            self.max_bounds,
            self.cell_size,
            self.n_cells
        )


class NBodySystem:
    def __init__(self, filename, ncells_per_dir: tuple[int, int, int] = (10, 10, 10)):
        positions = []
        velocities = []
        masses = []

        self.max_mass = 0.0
        self.box = np.array([[-1.0e-6, -1.0e-6, -1.0e-6], [1.0e-6, 1.0e-6, 1.0e-6]], dtype=np.float64)

        with open(filename, "r") as fich:
            line = fich.readline()
            while line:
                data = line.split()
                masses.append(float(data[0]))
                positions.append([float(data[1]), float(data[2]), float(data[3])])
                velocities.append([float(data[4]), float(data[5]), float(data[6])])

                self.max_mass = max(self.max_mass, masses[-1])

                for i in range(3):
                    self.box[0][i] = min(self.box[0][i], positions[-1][i] - 1.0e-6)
                    self.box[1][i] = max(self.box[1][i], positions[-1][i] + 1.0e-6)

                line = fich.readline()

        self.positions = np.array(positions, dtype=np.float32)
        self.velocities = np.array(velocities, dtype=np.float32)
        self.masses = np.array(masses, dtype=np.float32)
        self.colors = [generate_star_color(m) for m in masses]
        self.grid = SpatialGrid(self.positions, ncells_per_dir)
        self.grid.update(self.positions, self.masses)

    def update_positions(self, dt):
        a = compute_acceleration(
            self.positions,
            self.masses,
            self.grid.cell_start_indices,
            self.grid.body_indices,
            self.grid.cell_masses,
            self.grid.cell_com_positions,
            self.grid.min_bounds,
            self.grid.max_bounds,
            self.grid.cell_size,
            self.grid.n_cells
        )

        self.positions += self.velocities * dt + 0.5 * a * dt * dt
        self.grid.update(self.positions, self.masses)

        a_new = compute_acceleration(
            self.positions,
            self.masses,
            self.grid.cell_start_indices,
            self.grid.body_indices,
            self.grid.cell_masses,
            self.grid.cell_com_positions,
            self.grid.min_bounds,
            self.grid.max_bounds,
            self.grid.cell_size,
            self.grid.n_cells
        )

        self.velocities += 0.5 * (a + a_new) * dt
        return self.positions


# ============================================================
# MPI
# ============================================================

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if size != 2:
    if rank == 0:
        print("Erreur : lancer ce programme avec exactement 2 processus.")
        print("Exemple : mpiexec -n 2 python nbodies_grid_numba_mpi_display.py data/galaxy_5000 0.0015 15 15 1")
    sys.exit(1)

filename = "data/galaxy_1000"
dt = 0.001
n_cells_per_dir = (20, 20, 1)

if len(sys.argv) > 1:
    filename = sys.argv[1]
if len(sys.argv) > 2:
    dt = float(sys.argv[2])
if len(sys.argv) > 5:
    n_cells_per_dir = (int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))

system: NBodySystem


def display_updater(dt_local: float):
    """
    Fonction appelée côté affichage (rang 0).
    Elle reçoit la nouvelle position calculée par le rang 1.
    """
    positions = comm.recv(source=1, tag=0)
    return positions


def compute_loop_and_send():
    """
    Boucle côté calcul (rang 1).
    Calcule les nouvelles positions puis les envoie au rang 0.
    """
    global system
    while True:
        system.update_positions(dt)
        comm.send(system.positions, dest=0, tag=0)


def run_simulation_mpi_display(filename, geometry=(800, 600), ncells_per_dir=(10, 10, 10), dt=0.001):
    global system

    if rank == 1:
        # Processus calcul
        system = NBodySystem(filename, ncells_per_dir=ncells_per_dir)

        # Envoi initial des infos nécessaires à l'affichage
        init_data = {
            "positions": system.positions,
            "colors": system.colors,
            "intensity": np.clip(system.masses / system.max_mass, 0.5, 1.0),
            "box": [
                [system.box[0][0], system.box[1][0]],
                [system.box[0][1], system.box[1][1]],
                [system.box[0][2], system.box[1][2]]
            ]
        }
        comm.send(init_data, dest=0, tag=1)

        # Puis boucle calcul + envoi
        compute_loop_and_send()

    elif rank == 0:
        # Processus affichage
        init_data = comm.recv(source=1, tag=1)

        pos = init_data["positions"]
        col = init_data["colors"]
        intensity = init_data["intensity"]
        box = init_data["box"]

        visu = visualizer3d.Visualizer3D(pos, col, intensity, box)
        visu.run(updater=display_updater, dt=dt)


print(f"[rank {rank}] Simulation de {filename} avec dt = {dt} et grille {n_cells_per_dir}")
run_simulation_mpi_display(filename, ncells_per_dir=n_cells_per_dir, dt=dt)