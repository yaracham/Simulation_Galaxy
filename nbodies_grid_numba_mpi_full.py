import numpy as np
import sys
import time
from mpi4py import MPI
from numba import njit, prange

# ============================================================
# Constante gravitationnelle
# ============================================================
G = 1.560339e-13

# largeur des cellules fantômes en nombre de cellules
GHOST_WIDTH = 2


# ============================================================
# Fonctions utilitaires
# ============================================================
def split_cells_1d(ncells: int, nranks: int):
    starts = np.zeros(nranks, dtype=np.int64)
    ends = np.zeros(nranks, dtype=np.int64)
    base = ncells // nranks
    rem = ncells % nranks

    cur = 0
    for r in range(nranks):
        extra = 1 if r < rem else 0
        starts[r] = cur
        ends[r] = cur + base + extra
        cur = ends[r]
    return starts, ends


@njit
def clamp_cell_idx(cell_idx: np.ndarray, n_cells: np.ndarray):
    for i in range(3):
        if cell_idx[i] < 0:
            cell_idx[i] = 0
        elif cell_idx[i] >= n_cells[i]:
            cell_idx[i] = n_cells[i] - 1


@njit
def get_cell_idx(pos: np.ndarray, grid_min: np.ndarray, cell_size: np.ndarray, n_cells: np.ndarray):
    cell_idx = np.floor((pos - grid_min) / cell_size).astype(np.int64)
    clamp_cell_idx(cell_idx, n_cells)
    return cell_idx


def owner_of_cell_x(ix: int, starts: np.ndarray, ends: np.ndarray) -> int:
    for r in range(len(starts)):
        if starts[r] <= ix < ends[r]:
            return r
    return len(starts) - 1


# ============================================================
# Lecture du fichier
# ============================================================
def load_system(filename):
    positions = []
    velocities = []
    masses = []

    box = np.array([[-1.0e-6, -1.0e-6, -1.0e-6],
                    [ 1.0e-6,  1.0e-6,  1.0e-6]], dtype=np.float64)

    with open(filename, "r") as f:
        for line in f:
            data = line.split()
            m = float(data[0])
            x, y, z = float(data[1]), float(data[2]), float(data[3])
            vx, vy, vz = float(data[4]), float(data[5]), float(data[6])

            masses.append(m)
            positions.append([x, y, z])
            velocities.append([vx, vy, vz])

            box[0, 0] = min(box[0, 0], x - 1.0e-6)
            box[0, 1] = min(box[0, 1], y - 1.0e-6)
            box[0, 2] = min(box[0, 2], z - 1.0e-6)

            box[1, 0] = max(box[1, 0], x + 1.0e-6)
            box[1, 1] = max(box[1, 1], y + 1.0e-6)
            box[1, 2] = max(box[1, 2], z + 1.0e-6)

    return (
        np.array(positions, dtype=np.float32),
        np.array(velocities, dtype=np.float32),
        np.array(masses, dtype=np.float32),
        box
    )


# ============================================================
# Construction des tableaux globaux de cellules
# ============================================================
@njit
def build_local_cell_sums(positions, masses, grid_min, cell_size, n_cells):
    n_total_cells = n_cells[0] * n_cells[1] * n_cells[2]

    local_mass = np.zeros(n_total_cells, dtype=np.float64)
    local_mx = np.zeros(n_total_cells, dtype=np.float64)
    local_my = np.zeros(n_total_cells, dtype=np.float64)
    local_mz = np.zeros(n_total_cells, dtype=np.float64)

    for i in range(positions.shape[0]):
        cell_idx = np.floor((positions[i] - grid_min) / cell_size).astype(np.int64)
        clamp_cell_idx(cell_idx, n_cells)
        morse = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]

        m = masses[i]
        local_mass[morse] += m
        local_mx[morse] += m * positions[i, 0]
        local_my[morse] += m * positions[i, 1]
        local_mz[morse] += m * positions[i, 2]

    return local_mass, local_mx, local_my, local_mz


def compute_global_cells(local_positions, local_masses, grid_min, cell_size, n_cells, comm):
    local_mass, local_mx, local_my, local_mz = build_local_cell_sums(
        local_positions, local_masses, grid_min, cell_size, n_cells
    )

    global_mass = np.zeros_like(local_mass)
    global_mx = np.zeros_like(local_mx)
    global_my = np.zeros_like(local_my)
    global_mz = np.zeros_like(local_mz)

    comm.Allreduce(local_mass, global_mass, op=MPI.SUM)
    comm.Allreduce(local_mx, global_mx, op=MPI.SUM)
    comm.Allreduce(local_my, global_my, op=MPI.SUM)
    comm.Allreduce(local_mz, global_mz, op=MPI.SUM)

    global_com = np.zeros((global_mass.shape[0], 3), dtype=np.float32)
    nz = global_mass > 0.0
    global_com[nz, 0] = (global_mx[nz] / global_mass[nz]).astype(np.float32)
    global_com[nz, 1] = (global_my[nz] / global_mass[nz]).astype(np.float32)
    global_com[nz, 2] = (global_mz[nz] / global_mass[nz]).astype(np.float32)

    return global_mass.astype(np.float32), global_com


# ============================================================
# Echange des cellules fantômes
# ============================================================
def exchange_ghosts(local_positions, local_masses, grid_min, cell_size, n_cells,
                    x_start, x_end, rank, size, comm):
    if local_positions.shape[0] == 0:
        left_mask = np.zeros(0, dtype=bool)
        right_mask = np.zeros(0, dtype=bool)
        cell_x = np.zeros(0, dtype=np.int64)
    else:
        cell_x = np.floor((local_positions[:, 0] - grid_min[0]) / cell_size[0]).astype(np.int64)
        cell_x = np.clip(cell_x, 0, n_cells[0] - 1)

        left_mask = cell_x < min(x_start + GHOST_WIDTH, x_end)
        right_mask = cell_x >= max(x_end - GHOST_WIDTH, x_start)

    send_left = (
        local_positions[left_mask].copy(),
        local_masses[left_mask].copy()
    )
    send_right = (
        local_positions[right_mask].copy(),
        local_masses[right_mask].copy()
    )

    left_rank = rank - 1 if rank > 0 else MPI.PROC_NULL
    right_rank = rank + 1 if rank < size - 1 else MPI.PROC_NULL

    recv_from_left = comm.sendrecv(send_right, dest=right_rank, sendtag=10,
                                   source=left_rank, recvtag=10)
    recv_from_right = comm.sendrecv(send_left, dest=left_rank, sendtag=11,
                                    source=right_rank, recvtag=11)

    ghost_pos_parts = []
    ghost_mass_parts = []

    if recv_from_left is not None and recv_from_left[0].shape[0] > 0:
        ghost_pos_parts.append(recv_from_left[0])
        ghost_mass_parts.append(recv_from_left[1])

    if recv_from_right is not None and recv_from_right[0].shape[0] > 0:
        ghost_pos_parts.append(recv_from_right[0])
        ghost_mass_parts.append(recv_from_right[1])

    if len(ghost_pos_parts) == 0:
        ghost_positions = np.empty((0, 3), dtype=np.float32)
        ghost_masses = np.empty((0,), dtype=np.float32)
    else:
        ghost_positions = np.vstack(ghost_pos_parts).astype(np.float32)
        ghost_masses = np.concatenate(ghost_mass_parts).astype(np.float32)

    return ghost_positions, ghost_masses


# ============================================================
# Construction locale des listes de corps par cellule
# (sur étoiles locales + fantômes)
# ============================================================
@njit
def build_cell_lists(all_positions, all_masses, grid_min, cell_size, n_cells):
    n_total_cells = n_cells[0] * n_cells[1] * n_cells[2]
    n_bodies = all_positions.shape[0]

    cell_start = np.full(n_total_cells + 1, -1, dtype=np.int64)
    body_indices = np.empty(n_bodies, dtype=np.int64)

    counts = np.zeros(n_total_cells, dtype=np.int64)

    for i in range(n_bodies):
        cell_idx = np.floor((all_positions[i] - grid_min) / cell_size).astype(np.int64)
        clamp_cell_idx(cell_idx, n_cells)
        morse = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]
        counts[morse] += 1

    run = 0
    for c in range(n_total_cells):
        cell_start[c] = run
        run += counts[c]
    cell_start[n_total_cells] = run

    current = np.zeros(n_total_cells, dtype=np.int64)

    for i in range(n_bodies):
        cell_idx = np.floor((all_positions[i] - grid_min) / cell_size).astype(np.int64)
        clamp_cell_idx(cell_idx, n_cells)
        morse = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1]
        idx = cell_start[morse] + current[morse]
        body_indices[idx] = i
        current[morse] += 1

    return cell_start, body_indices


# ============================================================
# Calcul local des accélérations
# ============================================================
@njit(parallel=True)
def compute_acceleration_local(
    owned_positions,
    owned_masses,
    all_positions,
    all_masses,
    n_owned,
    cell_start,
    body_indices,
    global_cell_masses,
    global_cell_com,
    grid_min,
    cell_size,
    n_cells
):
    a = np.zeros_like(owned_positions)

    for ibody in prange(n_owned):
        pos = owned_positions[ibody]
        cell_idx = np.floor((pos - grid_min) / cell_size).astype(np.int64)
        clamp_cell_idx(cell_idx, n_cells)

        ax = 0.0
        ay = 0.0
        az = 0.0

        for ix in range(n_cells[0]):
            for iy in range(n_cells[1]):
                for iz in range(n_cells[2]):
                    morse = ix + iy * n_cells[0] + iz * n_cells[0] * n_cells[1]

                    if (abs(ix - cell_idx[0]) > 2) or (abs(iy - cell_idx[1]) > 2) or (abs(iz - cell_idx[2]) > 2):
                        cell_mass = global_cell_masses[morse]
                        if cell_mass > 0.0:
                            dx = global_cell_com[morse, 0] - pos[0]
                            dy = global_cell_com[morse, 1] - pos[1]
                            dz = global_cell_com[morse, 2] - pos[2]
                            dist2 = dx * dx + dy * dy + dz * dz
                            if dist2 > 1.0e-20:
                                dist = np.sqrt(dist2)
                                inv_dist3 = 1.0 / (dist * dist * dist)
                                coeff = G * cell_mass * inv_dist3
                                ax += coeff * dx
                                ay += coeff * dy
                                az += coeff * dz
                    else:
                        start = cell_start[morse]
                        end = cell_start[morse + 1]
                        for j in range(start, end):
                            idx = body_indices[j]
                            if idx < n_owned and idx == ibody:
                                continue
                            dx = all_positions[idx, 0] - pos[0]
                            dy = all_positions[idx, 1] - pos[1]
                            dz = all_positions[idx, 2] - pos[2]
                            dist2 = dx * dx + dy * dy + dz * dz
                            if dist2 > 1.0e-20:
                                dist = np.sqrt(dist2)
                                inv_dist3 = 1.0 / (dist * dist * dist)
                                coeff = G * all_masses[idx] * inv_dist3
                                ax += coeff * dx
                                ay += coeff * dy
                                az += coeff * dz

        a[ibody, 0] = ax
        a[ibody, 1] = ay
        a[ibody, 2] = az

    return a


# ============================================================
# Migration des étoiles entre processus
# ============================================================
def migrate_bodies(local_positions, local_velocities, local_masses,
                   grid_min, cell_size, n_cells, x_starts, x_ends, comm):
    size = comm.Get_size()

    send_pos = [[] for _ in range(size)]
    send_vel = [[] for _ in range(size)]
    send_mass = [[] for _ in range(size)]

    for i in range(local_positions.shape[0]):
        ix = int(np.floor((local_positions[i, 0] - grid_min[0]) / cell_size[0]))
        ix = max(0, min(ix, n_cells[0] - 1))
        dest = owner_of_cell_x(ix, x_starts, x_ends)

        send_pos[dest].append(local_positions[i])
        send_vel[dest].append(local_velocities[i])
        send_mass[dest].append(local_masses[i])

    send_pos = [
        np.array(x, dtype=np.float32).reshape((-1, 3)) if len(x) > 0 else np.empty((0, 3), dtype=np.float32)
        for x in send_pos
    ]
    send_vel = [
        np.array(x, dtype=np.float32).reshape((-1, 3)) if len(x) > 0 else np.empty((0, 3), dtype=np.float32)
        for x in send_vel
    ]
    send_mass = [
        np.array(x, dtype=np.float32) if len(x) > 0 else np.empty((0,), dtype=np.float32)
        for x in send_mass
    ]

    recv_pos = comm.alltoall(send_pos)
    recv_vel = comm.alltoall(send_vel)
    recv_mass = comm.alltoall(send_mass)

    new_positions = np.vstack(recv_pos).astype(np.float32) if len(recv_pos) > 0 else np.empty((0, 3), dtype=np.float32)
    new_velocities = np.vstack(recv_vel).astype(np.float32) if len(recv_vel) > 0 else np.empty((0, 3), dtype=np.float32)
    new_masses = np.concatenate(recv_mass).astype(np.float32) if len(recv_mass) > 0 else np.empty((0,), dtype=np.float32)

    if new_positions.shape[0] == 0:
        new_positions = np.empty((0, 3), dtype=np.float32)
        new_velocities = np.empty((0, 3), dtype=np.float32)
        new_masses = np.empty((0,), dtype=np.float32)

    return new_positions, new_velocities, new_masses


# ============================================================
# Simulation
# ============================================================
def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    filename = "data/galaxy_5000"
    dt = 0.0015
    n_cells = (15, 15, 1)
    nsteps = 20

    if len(sys.argv) > 1:
        filename = sys.argv[1]
    if len(sys.argv) > 2:
        dt = float(sys.argv[2])
    if len(sys.argv) > 5:
        n_cells = (int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    if len(sys.argv) > 6:
        nsteps = int(sys.argv[6])

    n_cells = np.array(n_cells, dtype=np.int64)

    if rank == 0:
        positions, velocities, masses, box = load_system(filename)
    else:
        positions = None
        velocities = None
        masses = None
        box = None

    positions = comm.bcast(positions, root=0)
    velocities = comm.bcast(velocities, root=0)
    masses = comm.bcast(masses, root=0)
    box = comm.bcast(box, root=0)

    grid_min = box[0].astype(np.float32)
    grid_max = box[1].astype(np.float32)
    cell_size = ((grid_max - grid_min) / n_cells).astype(np.float32)

    x_starts, x_ends = split_cells_1d(int(n_cells[0]), size)
    x_start = int(x_starts[rank])
    x_end = int(x_ends[rank])

    # Répartition initiale
    init_ix = np.floor((positions[:, 0] - grid_min[0]) / cell_size[0]).astype(np.int64)
    init_ix = np.clip(init_ix, 0, n_cells[0] - 1)

    owned_mask = np.logical_and(init_ix >= x_start, init_ix < x_end)

    local_positions = positions[owned_mask].copy()
    local_velocities = velocities[owned_mask].copy()
    local_masses = masses[owned_mask].copy()

    comm.Barrier()
    t0 = time.perf_counter()

    for step in range(nsteps):
        # ----- a(t)
        global_cell_masses, global_cell_com = compute_global_cells(
            local_positions, local_masses, grid_min, cell_size, n_cells, comm
        )

        ghost_positions, ghost_masses = exchange_ghosts(
            local_positions, local_masses, grid_min, cell_size, n_cells,
            x_start, x_end, rank, size, comm
        )

        all_positions = np.vstack([local_positions, ghost_positions]).astype(np.float32)
        all_masses = np.concatenate([local_masses, ghost_masses]).astype(np.float32)
        n_owned = local_positions.shape[0]

        cell_start, body_indices = build_cell_lists(
            all_positions, all_masses, grid_min, cell_size, n_cells
        )

        a = compute_acceleration_local(
            local_positions, local_masses,
            all_positions, all_masses, n_owned,
            cell_start, body_indices,
            global_cell_masses, global_cell_com,
            grid_min, cell_size, n_cells
        )

        # Verlet : positions
        local_positions = local_positions + local_velocities * dt + 0.5 * a * dt * dt

        # ----- a(t + dt)
        global_cell_masses_new, global_cell_com_new = compute_global_cells(
            local_positions, local_masses, grid_min, cell_size, n_cells, comm
        )

        ghost_positions_new, ghost_masses_new = exchange_ghosts(
            local_positions, local_masses, grid_min, cell_size, n_cells,
            x_start, x_end, rank, size, comm
        )

        all_positions_new = np.vstack([local_positions, ghost_positions_new]).astype(np.float32)
        all_masses_new = np.concatenate([local_masses, ghost_masses_new]).astype(np.float32)

        cell_start_new, body_indices_new = build_cell_lists(
            all_positions_new, all_masses_new, grid_min, cell_size, n_cells
        )

        a_new = compute_acceleration_local(
            local_positions, local_masses,
            all_positions_new, all_masses_new, n_owned,
            cell_start_new, body_indices_new,
            global_cell_masses_new, global_cell_com_new,
            grid_min, cell_size, n_cells
        )

        # Verlet : vitesses
        local_velocities = local_velocities + 0.5 * (a + a_new) * dt

        # Migration des étoiles entre processus
        local_positions, local_velocities, local_masses = migrate_bodies(
            local_positions, local_velocities, local_masses,
            grid_min, cell_size, n_cells, x_starts, x_ends, comm
        )

    comm.Barrier()
    t1 = time.perf_counter()

    local_n = np.array([local_positions.shape[0]], dtype=np.int64)
    all_n = None
    if rank == 0:
        all_n = np.empty(size, dtype=np.int64)
    comm.Gather(local_n, all_n, root=0)

    if rank == 0:
        print()
        print("===== BILAN MPI + NUMBA =====")
        print(f"Fichier                 : {filename}")
        print(f"Nombre de processus MPI : {size}")
        print(f"Threads Numba           : variable NUMBA_NUM_THREADS")
        print(f"Grille                  : ({n_cells[0]}, {n_cells[1]}, {n_cells[2]})")
        print(f"Pas de temps            : {dt}")
        print(f"Nombre d'iterations     : {nsteps}")
        print(f"Temps total             : {t1 - t0:.6f} s")
        print(f"Temps moyen / iteration : {(t1 - t0)/nsteps:.6f} s")
        print(f"Répartition finale      : {all_n}")


if __name__ == "__main__":
    main()