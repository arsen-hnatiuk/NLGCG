# The Adaptive Refinement algorithm, as presented in https://arxiv.org/pdf/2301.07555

import numpy as np
import jax
import jax.numpy as jnp
from typing import Callable
import logging
import time
import cvxpy as cp
from itertools import product
from lib.measure import Measure
from lib.ssn import SSN

jax.config.update("jax_enable_x64", True)
_ = jnp.zeros(0)

logging.basicConfig(
    level=logging.DEBUG,
)


class AdaptiveRefinement:
    def __init__(
        self,
        observations: np.ndarray,
        j: Callable,
        p: Callable,  # Dual variable
        grad_p: Callable,
        hess_p: Callable,
        inverse_quadrature: np.ndarray,
        Omega: np.ndarray,
        kernel: Callable,
        constant_dim: int,
        kernel_dim: int,
        alpha: float,
        target: np.ndarray,
        g: Callable,
        f: Callable,
        grad_f: Callable,
        hess_f: Callable,
        variance_exponent: float = 0,
        ssn_steps: int = 100,
    ):
        self.observations = observations
        self.variance_exponent = variance_exponent
        self.j = j
        self.p = p
        self.grad_p = grad_p
        self.hess_p = hess_p
        self.inverse_quadrature = inverse_quadrature
        self.Omega = Omega
        self.machine_precision = 5e-14
        self.kernel = kernel
        self.constant_dim = constant_dim
        self.kernel_dim = kernel_dim
        self.ssn_steps = ssn_steps
        self.alpha = alpha
        self.target = target
        self.g = g
        self.f = f
        self.grad_f = grad_f
        self.hess_f = hess_f
        self.split_configurations = np.array(
            list(product(range(2), repeat=self.Omega.shape[0]))
        )
        self.vol_factor = np.sqrt(self.Omega.shape[1])
        self.cvxpy_factor = 0.9

    def finite_dimensional_step(
        self,
        vertices_input: np.ndarray,
        coefs_input: np.ndarray,
        c: float,
        q_0: np.ndarray,
        log_results: bool = True,
    ) -> np.ndarray:
        t = time.perf_counter()
        cvxpy_len = len(vertices_input)
        q = self.dual_problem_solver(vertices_input, q_0)
        p_u = np.abs(self.kernel(vertices_input) @ q)
        active_indices = p_u >= self.alpha * self.cvxpy_factor
        vertices = vertices_input[active_indices].copy()
        u_input = np.hstack((coefs_input, c))
        coefs = coefs_input[active_indices].copy()
        cvxpy_time = time.perf_counter() - t

        t = time.perf_counter()
        K_support = np.hstack(
            (np.ones(self.constant_dim), np.zeros(self.kernel_dim - self.constant_dim))
        ).reshape(-1, 1)
        K_input = np.hstack((self.kernel(vertices_input).T, K_support))
        K_support = np.hstack((self.kernel(vertices).T, K_support))
        u_0 = np.hstack((coefs, c))
        ssn_len = len(u_0)
        ssn = SSN(
            K=K_support,
            alpha=self.alpha,
            target=self.target,
            M=float((self.f(K_support @ u_0) + self.g(u_0[:-1])) / self.alpha),
            g=self.g,
            f=self.f,
            grad_f=self.grad_f,
            hess_f=self.hess_f,
            invariable_kernel=np.zeros(len(K_support)),
            mode="unconstrained",
            maximum_iterations=self.ssn_steps,
            regularization="mixed",
        )
        ssn_solution = ssn.solve(
            tol=self.machine_precision, u_0=u_0, log_results=log_results
        )
        solutions = [ssn_solution, u_input]
        values = [
            self.f(K_support @ ssn_solution) + self.g(ssn_solution[:-1]),
            self.f(K_input @ u_input) + self.g(u_input[:-1]),
        ]
        best_index = np.argmin(values)
        best_sol = solutions[best_index]
        new_coefs = best_sol[:-1]
        new_c = best_sol[-1]
        if best_index:
            new_vertices = vertices_input[new_coefs != 0].copy()
        else:
            new_vertices = vertices[new_coefs != 0].copy()
        new_coefs = new_coefs[new_coefs != 0].copy()
        ssn_time = time.perf_counter() - t
        if log_results:
            logging.info(
                f"cvxpy: time {cvxpy_time:.3f} len {cvxpy_len}, ssn: {ssn_time:.3f} len {ssn_len}"
            )
        return new_vertices, new_coefs, new_c

    def dual_problem_solver(self, vertices: np.ndarray, q_0: np.ndarray) -> np.ndarray:
        # We assume that the loss function is quadratic
        q = cp.Variable(self.target.shape[0])
        q.value = q_0
        obj = cp.Maximize(-2 * self.target @ q - q @ self.inverse_quadrature @ q)
        kernel_vertices = self.kernel(vertices)
        constraints = [
            kernel_vertices @ q <= self.alpha,
            -kernel_vertices @ q <= self.alpha,
        ]
        prob = cp.Problem(obj, constraints)
        prob.solve(solver=cp.SCS, eps=1e-8, max_iters=10000)
        return q.value

    def split_cells(
        self,
        cell_names: list,
        cells_dict: dict,
        vertices_dict: dict,
        vertices: np.ndarray,
    ) -> tuple:
        new_vertices = []
        new_cells_names = []
        index_offset = len(vertices)
        for cell_name in cell_names:
            cell = cells_dict[cell_name]
            lower = cell[:, 0]
            upper = cell[:, 1]
            mid = (lower + upper) / 2
            diff = mid - lower
            for i, config in enumerate(self.split_configurations):
                new_cell_name = cell_name + str(config)
                new_lower = lower + config * diff
                new_upper = new_lower + diff
                new_cell = np.vstack((new_lower, new_upper)).T
                new_cell_vertices = new_cell[
                    np.arange(len(cell)), self.split_configurations
                ]
                if not len(new_vertices):
                    new_vertices = new_cell_vertices
                else:
                    new_vertices = np.vstack((new_vertices, new_cell_vertices))
                cells_dict[new_cell_name] = new_cell
                new_cells_names.append(new_cell_name)
            del cells_dict[cell_name]
            del vertices_dict[cell_name]
        vertices = np.vstack((vertices, new_vertices))
        unique_vertices, inverse_index = np.unique(
            vertices, axis=0, return_inverse=True
        )
        for i, new_cell_name in enumerate(new_cells_names):
            cell_vertex_indices = inverse_index[
                index_offset
                + i * len(self.split_configurations) : index_offset
                + (i + 1) * len(self.split_configurations)
            ]
            vertices_dict[new_cell_name] = cell_vertex_indices
        for cell_name in cells_dict.keys():
            if cell_name not in new_cells_names:
                cell_vertex_indices = inverse_index[np.array(vertices_dict[cell_name])]
                vertices_dict[cell_name] = cell_vertex_indices
        return cells_dict, vertices_dict, unique_vertices, new_cells_names

    def initiate(self) -> tuple:
        first_cell_name = "0"
        first_cell = np.zeros(self.Omega.shape)
        first_cell[:, 0] = self.Omega[:, 0] + 1e-3
        first_cell[:, 1] = self.Omega[:, 1] - 1e-3
        vertices = first_cell[np.arange(len(first_cell)), self.split_configurations]
        cells_dict = {first_cell_name: first_cell}
        vertices_dict = {first_cell_name: np.arange(len(vertices))}
        cells_dict, vertices_dict, vertices, new_cells_names = self.split_cells(
            [first_cell_name], cells_dict, vertices_dict, vertices
        )
        return cells_dict, vertices_dict, vertices

    def hess_bound(
        self, q: np.ndarray, cell: np.ndarray, vertices: np.ndarray
    ) -> float:
        # Unused, corresponds to the original bound proposed in the paper
        kappa = 0
        min_variance = np.min(vertices[:, 0])
        for obs_ind, obs in enumerate(self.observations):
            obs_in_cell = False
            for i, bound in enumerate(cell[1:]):
                if bound[0] <= obs[i] <= bound[1]:
                    obs_in_cell = True
                else:
                    obs_in_cell = False
                    break
            vertex_distances = np.linalg.norm(vertices[:, 1:] - obs, axis=1)
            if obs_in_cell:
                closest_point = obs.copy()
            else:
                closest_point = vertices[np.argmin(vertex_distances)][1:]
            min_dist = np.linalg.norm(obs - closest_point)
            max_dist = np.max(vertex_distances)
            adjusted_closest_point = np.hstack((closest_point, min_variance))

            kernel_factor = (
                self.kernel(adjusted_closest_point.reshape(1, -1))[0][obs_ind]
                / min_variance**2
            )
            summand_1 = max(
                abs(max_dist**2 / min_variance**2 - 1),
                abs(min_dist**2 / min_variance**2 - 1),
            )
            summand_2 = (
                max(
                    abs(2 - self.variance_exponent - max_dist**2 / min_variance**2),
                    abs(2 - self.variance_exponent - min_dist**2 / min_variance**2),
                )
                * 2
                * max_dist
                / min_variance
            )
            summand_31 = abs(
                self.variance_exponent**2
                - self.variance_exponent
                + (2 * self.variance_exponent - 3) * max_dist**2 / min_variance**2
                + max_dist**4 / min_variance**4
            )
            summand_32 = abs(
                self.variance_exponent**2
                - self.variance_exponent
                + (2 * self.variance_exponent - 3) * min_dist**2 / min_variance**2
                + min_dist**4 / min_variance**4
            )
            summand_33 = abs(2 * self.variance_exponent - 9 / 4)
            summand_3 = max(summand_31, summand_32, summand_33)
            hess_bound = kernel_factor * (summand_1 + summand_2 + summand_3)
            kappa += hess_bound * abs(q[obs_ind])
        return kappa

    def solve(
        self,
        max_iters: int = 1000,
        cells_dict: dict = {},
        vertices_dict: dict = {},
        vertices: np.ndarray = np.array([]),
        max_time: int = 1e6,
        log_results: bool = True,
        optimum: float = 0,
    ) -> tuple:
        t_0 = time.perf_counter()
        running_time = 0
        if len(cells_dict):
            cells_dict = cells_dict
            vertices_dict = vertices_dict
            vertices = vertices
        else:
            cells_dict, vertices_dict, vertices = self.initiate()
        active_set = vertices.copy()
        coefs = np.zeros(len(active_set))
        q = np.array(self.grad_f(self.kernel(active_set).T @ coefs))
        u = Measure()
        c = 0
        times = [time.perf_counter() - t_0]
        actives = [len(active_set)]
        supports = [len(u.coefficients)]
        us = [u.copy()]
        cs = [c]
        objective_values = [self.j(u, c)]
        for iter in range(max_iters):
            inner_t = time.perf_counter()
            if iter:
                # Determine which cells to subdivide
                subdivide_names = []
                subdivide_edge = 0

                t = time.perf_counter()
                p_vals = np.array(p_u(vertices))
                grad_p_vals = np.array(grad_p_u(vertices))
                hess_p_vals = np.array(hess_p_u(vertices))
                hess_norms = np.linalg.norm(hess_p_vals, axis=(1, 2))
                for cell_name in cells_dict.keys():
                    cell = cells_dict[cell_name]
                    cell_indices = vertices_dict[cell_name]
                    cell_vertices = vertices[cell_indices]
                    cell_edge = cell[0, 1] - cell[0, 0]
                    if cell_edge < subdivide_edge:
                        continue
                    cell_p_vals = p_vals[cell_indices]
                    cell_grad_p_vals = grad_p_vals[cell_indices]
                    kappa = np.max(hess_norms[cell_indices])
                    upper_bound = self.alpha
                    for vertex, p_val, grad_p_val in zip(
                        cell_vertices, cell_p_vals, cell_grad_p_vals
                    ):
                        inner_upper_bound = 0
                        for inner_vertex in cell_vertices:
                            local_bound = np.abs(
                                p_val + grad_p_val @ (inner_vertex - vertex)
                            ) + 0.5 * kappa * (inner_vertex - vertex) @ (
                                inner_vertex - vertex
                            )
                            if local_bound > inner_upper_bound:
                                inner_upper_bound = local_bound
                        if inner_upper_bound < upper_bound:
                            upper_bound = inner_upper_bound
                        if upper_bound < self.alpha:
                            break
                    lower_bound = (
                        np.max(np.linalg.norm(cell_grad_p_vals, axis=1))
                        - kappa * cell_edge * self.vol_factor
                    )
                    if upper_bound >= self.alpha and lower_bound <= 0:
                        if cell_edge > subdivide_edge:
                            subdivide_names = [cell_name]
                            subdivide_edge = cell_edge
                        elif cell_edge == subdivide_edge:
                            subdivide_names.append(cell_name)

                # Subdivide cells
                new_vertices = []
                new_indices = np.array([])
                cells_dict, vertices_dict, vertices, new_cells_names = self.split_cells(
                    subdivide_names, cells_dict, vertices_dict, vertices
                )
                for name in new_cells_names:
                    local_indices = vertices_dict[name]
                    if not len(new_indices):
                        new_indices = local_indices
                    else:
                        new_indices = np.hstack((new_indices, local_indices))
                unique_new_indices = np.unique(new_indices)
                new_vertices = vertices[unique_new_indices]
                active_set_raw = np.vstack((active_set, new_vertices))
                coefs_raw = np.hstack((coefs, np.zeros(len(new_vertices))))
                active_set, unique_indices = np.unique(
                    active_set_raw, axis=0, return_index=True
                )
                coefs = coefs_raw[unique_indices]
                if log_results:
                    logging.info(f"outer_time: {time.perf_counter()-t:.3f}")

                del p_vals
                del grad_p_vals
                del hess_p_vals
                del active_set_raw

            # Determine iterate measure
            actives.append(len(active_set))
            active_set, coefs, c = self.finite_dimensional_step(
                active_set, coefs, c, q, log_results=log_results
            )
            q = np.array(
                self.grad_f(
                    self.kernel(active_set).T @ coefs + c * np.ones(len(self.target))
                )
            )
            u = Measure(support=active_set, coefficients=coefs)
            inactive_time = 0
            times.append(time.perf_counter() - t_0)
            objective_values.append(self.j(u, c))
            supports.append(len(u.coefficients))
            us.append(u.copy())
            cs.append(c)
            if log_results:
                logging.info(
                    f"{iter + 1}: cells: {len(cells_dict)}, support: {len(u.coefficients)}, objective: {self.j(u, c):.16E}"
                )
            if time.perf_counter() - t_0 > max_time:
                break
            if abs(objective_values[-1] - optimum) < 1e-12:
                break
            p_u = self.p(u, c)
            grad_p_u = self.grad_p(u, c)
            hess_p_u = self.hess_p(u, c)
            running_time += time.perf_counter() - inner_t - inactive_time

        logging.info(
            f"Adaptive refinement exited after {times[-1]:.3E} seconds with sparsity {len(u.support)} to objective value {objective_values[-1]:.14E}"
        )

        return (
            cells_dict,
            vertices_dict,
            vertices,
            us,
            cs,
            objective_values,
            times,
            actives,
            supports,
        )
