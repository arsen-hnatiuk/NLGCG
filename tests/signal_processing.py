import numpy as np
import os
import jax
import jax.numpy as jnp
import logging
import sys
import matplotlib.pyplot as plt
import pickle
from pathlib import Path

from threading import Thread
from queue import Queue
from scipy import stats

module_path = Path(__file__).resolve().parent.parent
if module_path not in sys.path:
    sys.path.append(str(module_path))
src_path = (module_path / "src").resolve()
if src_path not in sys.path:
    sys.path.append(str(src_path))

from src.lib.measure import Measure

os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=true"
    " intra_op_parallelism_threads=0"
    " xla_python_client_preallocate=false"
    " xla_python_client_mem_fraction=0.5"
)

logging.getLogger().setLevel(logging.INFO)
# init jax
jax.config.update("jax_enable_x64", True)
_ = jnp.zeros(0)

# Generate Data and Define Functions

observation_resolution = 120
Omega = np.array([[0, observation_resolution // 2]])
alpha = 1e-1
true_sources = np.array([[3.125], [7.0], [np.sqrt(179.0)]])
true_weights = np.array([-1.0, 0.7, 0.5])
true_measure = Measure(support=true_sources, coefficients=true_weights)
max_radius = (Omega[0][1] - Omega[0][0]) / 100.0
optimum = 0.21975385192787872
tol = 1e-10
resolution = 0.1  # time resolution for the plots (seconds)
frame_size = 100  # Time frame tracked for the residuals (seconds)
temperature = 1
newton_tolerance = 1  # 2e-2


def define_experiment():
    observations = np.arange(0, 1, 1 / observation_resolution)

    train_quadrature = np.eye(len(observations))
    inverse_train_quadrature = np.linalg.inv(train_quadrature)

    @jax.jit
    def singleton_kernel(omega: float):
        return jnp.sin(2 * jnp.pi * omega * observations)

    kernel = jax.vmap(singleton_kernel)

    target = true_measure.duality_pairing(kernel)

    @jax.jit
    def g(w: np.ndarray) -> float:
        return alpha * jnp.linalg.norm(w, ord=1)

    @jax.jit
    def f(y):
        residuum = y - target
        return 0.5 * residuum @ train_quadrature @ residuum

    grad_f = jax.jit(jax.grad(f))
    hess_f = jax.jit(jax.hessian(f))

    @jax.jit
    def _j(coefficients, support, c):
        if support.shape[0] > 0:
            values = kernel(support)
            y = values.T @ coefficients
        else:
            y = 0
        return f(y + c * jnp.ones(target.shape)) + g(coefficients)

    def j(u: Measure, c: float):
        return _j(u.coefficients, u.support, c)

    @jax.jit
    def p_raw(parameters: np.ndarray, c: float, omega: np.ndarray):
        coefficients = parameters[:, 0]
        support = parameters[:, 1:]
        Ku = jnp.tensordot(kernel(support), coefficients, axes=([0], [0]))
        constant_term = c * jnp.ones(len(target))
        return singleton_kernel(omega) @ -grad_f(Ku + constant_term)

    grad_p_raw = jax.jit(jax.grad(p_raw, argnums=2))
    hess_p_raw = jax.jit(jax.hessian(p_raw, argnums=2))

    p_raw = jax.jit(jax.vmap(p_raw, in_axes=(None, None, 0), out_axes=0))
    grad_p_raw = jax.jit(jax.vmap(grad_p_raw, in_axes=(None, None, 0), out_axes=0))
    hess_p_raw = jax.jit(jax.vmap(hess_p_raw, in_axes=(None, None, 0), out_axes=0))

    p = lambda u, c: lambda omega: p_raw(u.to_matrix(len(Omega)), c, omega)
    grad_p = lambda u, c: lambda omega: grad_p_raw(u.to_matrix(len(Omega)), c, omega)
    hess_p = lambda u, c: lambda omega: hess_p_raw(u.to_matrix(len(Omega)), c, omega)

    # Parameterized versions of f and j
    @jax.jit
    def f_N(raw_input: np.ndarray) -> float:
        constant = raw_input[-1]
        input = raw_input[:-1].reshape(-1, Omega.shape[0] + 1)
        weights = input[:, 0]
        omega = input[:, 1:]
        return f(kernel(omega).T @ weights + constant * jnp.ones(target.shape))

    @jax.jit
    def j_N(raw_input: np.ndarray) -> float:
        input = raw_input[:-1].reshape(-1, Omega.shape[0] + 1)
        weights = input[:, 0]
        return f_N(raw_input) + g(weights)

    grad_f_N = jax.jit(jax.grad(f_N))
    hess_f_N = jax.jit(jax.hessian(f_N))
    grad_j_N = jax.jit(jax.grad(j_N))

    return (
        observations,
        target,
        kernel,
        g,
        f,
        f_N,
        grad_f,
        hess_f,
        grad_f_N,
        hess_f_N,
        j,
        j_N,
        p,
        grad_p,
        hess_p,
        grad_j_N,
        inverse_train_quadrature,
    )


def define_nlgcg_experiment():
    from nlgcg import NLGCG

    (
        observations,
        target,
        kernel,
        g,
        f,
        f_N,
        grad_f,
        hess_f,
        grad_f_N,
        hess_f_N,
        j,
        j_N,
        p,
        grad_p,
        hess_p,
        grad_j_N,
        inverse_quadrature,
    ) = define_experiment()
    exp = NLGCG(
        target=target,
        kernel=kernel,
        g=g,
        f=f,
        f_N=f_N,
        grad_f=grad_f,
        hess_f=hess_f,
        grad_f_N=grad_f_N,
        hess_f_N=hess_f_N,
        j=j,
        j_N=j_N,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        grad_j_N=grad_j_N,
        alpha=alpha,
        Omega=Omega,
        global_search_resolution=100,
        dual_variable_goodness=0.3,
        constant_dim=len(target),
        kernel_dim=len(target),
        newton_tolerance=newton_tolerance,
        max_radius=max_radius,
    )
    return exp, p


def define_particle_descent_experiment(
    m=50, a_parameter=0.001, b_parameter=0.0005, grad_tolerance=5e-11
):
    from src.lib.particle_descent import ParticleDescent

    (
        observations,
        target,
        kernel,
        g,
        f,
        f_N,
        grad_f,
        hess_f,
        grad_f_N,
        hess_f_N,
        j,
        j_N,
        p,
        grad_p,
        hess_p,
        grad_j_N,
        inverse_quadrature,
    ) = define_experiment()
    exp = ParticleDescent(
        m=m,
        j=j,
        p=p,
        grad_p=grad_p,
        Omega=Omega,
        a_parameter=a_parameter,
        b_parameter=b_parameter,
        kernel=kernel,
        constant_dim=len(target),
        kernel_dim=len(target),
        alpha=alpha,
        grad_f=grad_f,
        grad_tolerance=grad_tolerance,
    )
    return exp


def define_adaptive_refinement_experiment():
    # only import AdaptiveRefinement here, since cvxpy is not freethreading compatible
    from src.lib.adaptive_refinement import AdaptiveRefinement

    (
        observations,
        target,
        kernel,
        g,
        f,
        f_N,
        grad_f,
        hess_f,
        grad_f_N,
        hess_f_N,
        j,
        j_N,
        p,
        grad_p,
        hess_p,
        grad_j_N,
        inverse_quadrature,
    ) = define_experiment()
    exp = AdaptiveRefinement(
        observations=observations,
        j=j,
        p=p,
        grad_p=grad_p,
        hess_p=hess_p,
        inverse_quadrature=inverse_quadrature,
        Omega=Omega,
        kernel=kernel,
        constant_dim=len(target),
        kernel_dim=len(target),
        alpha=alpha,
        target=target,
        g=g,
        f=f,
        grad_f=grad_f,
        hess_f=hess_f,
        ssn_steps=1000,
    )
    return exp


def particle_matrix_get_experiment():
    # set paramter_factors like this for now, will be set directly before solve
    grad_tolerance = 1e-9
    a_parameter = 0.0000001
    b_parameter_factor = 0.1
    b_parameter = b_parameter_factor * a_parameter
    # set Nparticle to 0 for now, will be set directly before solve
    Nparticle = 0
    exp = define_particle_descent_experiment(
        m=Nparticle,
        a_parameter=a_parameter,
        b_parameter=b_parameter,
        grad_tolerance=grad_tolerance,
    )
    return exp


def particle_matrix_run_experiment(exp, args_dict: dict, name: str):
    # set the hyperparameters in exp
    exp.m = args_dict["n_particle"]
    b_parameter_factor = args_dict["b_parameter_factor"]
    exp.b_parameter = b_parameter_factor * exp.a_parameter

    def sucessful_conv(obj_val):
        return obj_val - optimum < 1e-3

    def callback(objective_values, pred_values):
        min_len = 999
        if sucessful_conv(objective_values[-1].item()):
            # early termination, no need to continue
            logging.info(f"\tterminating {name}: {args_dict} reached tolerance.")
            return True
        elif len(pred_values) > 2 * min_len:
            # do not try to diagnose early failure
            return False
            """
            # try to diagnose early non-sucessful convergence
            log_res = np.log(np.asarray(pred_values[-min_len:]))
            ks = np.arange(len(pred_values) - min_len, len(pred_values))
            res = stats.linregress(ks, log_res)
            log_th = res.slope / 3
            if log_th >= 0:
                print(f"when estimating {name} {args_dict}: {log_th} is not negative.")
                # if the estimated convergence rate has the wrong sign, continue
                return False
            theta_to_k = np.exp(log_th * ks)
            objs = np.asarray(objective_values[-min_len:])
            res = stats.linregress(theta_to_k, objs)
            obj_ext = res.intercept
            err_ext = objective_values[-1].item() - obj_ext
            if (obj_ext > optimum + abs(err_ext)):
                print(f"\tterminating {name} {args_dict}: {obj_ext} is too large to reach {optimum} at error {err_ext}.")
                return True
            else:
                print(f"\tnot terminating {name} {args_dict}: {obj_ext} is small enough to reach {optimum} at error {err_ext}.")
            """
        return False

    exp.callback = callback

    max_iters = int(1e6)
    u, c, objective_values, supports, times, local_success, diverged = exp.solve(
        max_iters=max_iters, max_time=5 * 60, mode="uniform"
    )
    logging.info(
        f"\t({name}): found optimum with value {objective_values[-1]}"
        f" (residual {objective_values[-1] - optimum})"
    )

    obj_val = objective_values[-1].item()
    global_success = sucessful_conv(obj_val)

    res_dict = {
        "success": global_success,
        "local_success": local_success,
        "obj": obj_val,
        "time": times[-1],
        "iters": len(times),
    }
    return res_dict


def particle_matrix_worker(tasks: Queue, results: Queue):
    exp = particle_matrix_get_experiment()
    while True:
        task = tasks.get()
        if task is None:
            logging.info("task is None, shutting down!")
            tasks.task_done()
            break
        else:
            name, args_dict = task
            res = particle_matrix_run_experiment(exp, args_dict, name)
            results.put((res, name, args_dict))
        tasks.task_done()


def create_particle_matrix(log_results):

    # Use NLGCG to get a truth solution
    exp, p = define_nlgcg_experiment()
    (
        us_nlgcg,
        cs_nlgcg,
        times_nlgcg,
        supports_nlgcg,
        inner_loop,
        lgcg_lazy,
        lgcg_total,
        objective_values_nlgcg,
        dropped_tot,
        epsilons,
        all_information,
    ) = exp.solve(
        tol=tol,
        temperature=temperature,
        log_results=log_results,
        optimum=optimum,
        max_time=frame_size,
    )
    u = us_nlgcg[-1]
    c = cs_nlgcg[-1]

    logging.info(
        f"Found optimimum with value {objective_values_nlgcg[-1]} (difference to ref {optimum} is {objective_values_nlgcg[-1] - optimum})"
    )
    logging.info(f"Constant {c}")
    logging.info(f"Solution {u}")

    # logging.getLogger().setLevel(logging.WARN)

    # set hyperparameters
    b_parameter_factor = 0.01
    runs_per_n_particle = {12: 100, 24: 100, 50: 50, 100: 50, 150: 30, 200: 20}

    tasks = Queue()
    results = Queue()
    if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled():
        n_thread = 8
    else:
        n_thread = 1
        logging.warning(
            "threading may not be useful with GIL enabled, use a threading enabled build and potentially `PYTHON_GIL=0 python`."
        )

    pool = [
        Thread(target=particle_matrix_worker, args=(tasks, results))
        for _ in range(n_thread)
    ]
    for w in pool:
        w.start()

    for n_particle, n_runs in runs_per_n_particle.items():
        # Particle Gradient Descent
        # run n_runs to determine success probability
        for it in range(n_runs):
            name = f"{it+1} of {n_runs}"
            args_dict = {
                "n_particle": n_particle,
                "b_parameter_factor": b_parameter_factor,
            }
            tasks.put((name, args_dict))

    # shutdown workers
    for _ in pool:
        tasks.put(None)
    tasks.join()
    for w in pool:
        w.join()

    res_list = []
    while not results.empty():
        res_list.append(results.get())

    logging.info("Results over all trials:")
    logging.info("\n".join([f"{res}" for res in res_list]))

    logging.info("Generating statistics:")
    stats_per_n_particle = {
        key: {
            "success": 0,
            "wrong_success": 0,
            "obj": 0,
            "time": 0,
            "iters": 0,
        }
        for key in runs_per_n_particle.keys()
    }
    for res_dict, name, args_dict in res_list:
        n_particle = args_dict["n_particle"]
        stats_n = stats_per_n_particle[n_particle]
        stats_n["success"] += res_dict["success"]
        if res_dict["local_success"] and not res_dict["success"]:
            stats_n["wrong_success"] += 1
        stats_n["obj"] += res_dict["obj"]
        stats_n["time"] += res_dict["time"]
        stats_n["iters"] += res_dict["iters"]

    def wilson_confidence_interval(successes, n, confidence_level=0.95):
        from scipy.stats import norm

        p = successes / n
        sigma = np.sqrt((p * (1 - p)) / n).item()
        z = norm.ppf((1 + confidence_level) / 2)
        z2on = (z**2) / n
        p_prime = (p + z2on / 2) / (1 + z2on)
        sigma_prime = (
            1 / (2 * n) * np.sqrt(4 * n * (p * (1 - p)) + n * z2on) / (1 + z2on)
        )
        lower_bound, upper_bound = p_prime - z * sigma_prime, p_prime + z * sigma_prime
        return p, sigma, (float(lower_bound), float(upper_bound)), n

    def mean(sum, n):
        avg = sum / n
        return avg

    res_stats = {
        n_part: {
            "success": wilson_confidence_interval(
                stats_n["success"], runs_per_n_particle[n_part]
            ),
            "wrong_success": wilson_confidence_interval(
                stats_n["wrong_success"], runs_per_n_particle[n_part]
            ),
            "obj": mean(stats_n["obj"], runs_per_n_particle[n_part]),
            "time": mean(stats_n["time"], runs_per_n_particle[n_part]),
            "iters": mean(stats_n["iters"], runs_per_n_particle[n_part]),
        }
        for n_part, stats_n in stats_per_n_particle.items()
    }

    logging.info("\n".join([f"{it}" for it in res_stats.items()]))
    logging.info(format_table(res_stats))


def format_table(res_stats):

    n_parts = []
    ps = []
    p_cis = []
    pws = []
    pw_cis = []
    times = []
    for n_part, stats_n in res_stats.items():
        n_parts.append(f"${2 * n_part}$")
        p, sigma, (lower_bound, upper_bound), n = stats_n["success"]
        ps.append(f"${p:.2f}$")
        p_cis.append(f"$[{lower_bound:.2f}, {upper_bound:.2f}]$")
        p, sigma, (lower_bound, upper_bound), n = stats_n["wrong_success"]
        pws.append(f"${p:.2f}$")
        pw_cis.append(f"$[{lower_bound:.2f}, {upper_bound:.2f}]$")
        times.append(f"${stats_n['time']:.1f}$")

    lines = []
    lines.append("\\begin{tabular}{l" + ("c" * len(n_parts)) + "}\n\\toprule")
    lines.append("$N$ & " + " & ".join(n_parts) + " \\\\ \\midrule")
    lines.append("$p_{\\text{conv}}$ & " + " & ".join(ps) + " \\\\")
    lines.append("conf. int. & " + " & ".join(p_cis) + " \\\\")
    lines.append("$p_{\\text{wrong-conv}}$ & " + " & ".join(pws) + " \\\\")
    lines.append("conf. int. & " + " & ".join(pw_cis) + " \\\\")
    lines.append("$t_{\\text{run}}$ & " + " & ".join(times) + " \\\\")
    lines.append("\\bottomrule\n\\end{tabular}")

    return "\n".join(lines)


def adapt_time(times, residuals, frame=100, resolution=1):
    to_return = []
    last_pos = 0
    last_res = residuals[0]
    for t in range(int(frame / resolution)):
        minimim_time = t * resolution
        maximum_time = (t + 1) * resolution
        added = False
        for i, (res, tim) in enumerate(zip(residuals[last_pos:], times[last_pos:])):
            if tim < maximum_time and tim >= minimim_time:
                to_return.append(res)
                last_res = res
                last_pos += i + 1
                added = True
                break
        if not added:
            to_return.append(last_res)
        if t * resolution >= times[-1]:
            break
    return to_return


def bring_to_same_length(arrays):
    max_length = max(len(arr) for arr in arrays)
    new_arrays = []
    for arr in arrays:
        if len(arr) < max_length:
            last_val = arr[-1]
            arr = arr + [last_val] * (max_length - len(arr))
        new_arrays.append(arr)
    return new_arrays


def compute_experiments(Nrun, log_results):
    # NLGCG
    for i in range(Nrun):
        logging.info(f"Running NLGCG (trial {i+1})")
        exp_nlgcg, p = define_nlgcg_experiment()
        (
            us_nlgcg,
            cs_nlgcg,
            times_nlgcg,
            supports_nlgcg,
            inner_loop,
            lgcg_lazy,
            lgcg_total,
            objective_values_nlgcg,
            dropped_tot,
            epsilons,
            all_information,
        ) = exp_nlgcg.solve(
            tol=tol,
            temperature=temperature,
            log_results=log_results,
            optimum=optimum,
            max_time=frame_size,
        )
        with open(f"{results_dir}/nlgcg_{i}.pkl", "wb") as file:
            pickle.dump((us_nlgcg, cs_nlgcg, times_nlgcg), file)
        del exp_nlgcg
        jax.clear_caches()

    # CPGD Stochastic
    for i in range(Nrun):
        diverged = True
        while diverged:
            logging.info(f"Running CPGD (trial {i+1})")
            exp_particle = define_particle_descent_experiment()
            (
                us_particle,
                cs_particle,
                objective_values_particle,
                supports_particle,
                times_particle,
                success,
                diverged,
            ) = exp_particle.solve(
                max_time=frame_size, mode="exponential", log_results=log_results
            )
            del exp_particle
            jax.clear_caches()
        with open(f"{results_dir}/particle_{i}.pkl", "wb") as file:
            pickle.dump((us_particle, cs_particle, times_particle), file)

    # Adaptive Refinement
    logging.info("Running adaptive refinement")
    exp_adaptive = define_adaptive_refinement_experiment()
    (
        cells_dict,
        vertices_dict,
        vertices,
        us_adaptive,
        cs_adaptive,
        objective_values_adaptive,
        times_adaptive,
        actives,
        supports_adaptive,
    ) = exp_adaptive.solve(
        max_time=frame_size, log_results=log_results, optimum=optimum
    )
    del exp_adaptive
    jax.clear_caches()
    with open(f"{results_dir}/adaptive_0.pkl", "wb") as file:
        pickle.dump((us_adaptive, cs_adaptive, times_adaptive, actives), file)


def create_plots(Nrun, log_results, run_experiments):
    if run_experiments:
        logging.info("Running all experiments")
        compute_experiments(Nrun, log_results)
    else:
        logging.info("Skipping experiments, processing results")
    exp_nlgcg, p = define_nlgcg_experiment()

    # NLGCG
    nlgcg_residuals = []
    nlgcg_supports = []
    nlgcg_supports_time = []
    nlgcg_converged = 0
    for i in range(Nrun):
        logging.info(f"Processing NLGCG (trial {i+1})")

        try:
            filename = f"{results_dir}/nlgcg_{i}.pkl"
            with open(filename, "rb") as file:
                us_nlgcg, cs_nlgcg, times_nlgcg = pickle.load(file)
        except FileNotFoundError:
            text_bit = filename.split("/")[-1].split(".")[0]
            algo_name = text_bit.split("_")[0]
            run_number = text_bit.split("_")[1]
            logging.error(
                f"Run {run_number} of algorithm {algo_name} not found. Use --run_experiments to generate results."
            )
            return

        supports_nlgcg = [len(u.coefficients) for u in us_nlgcg]
        nlgcg_supports.append(supports_nlgcg.copy())
        objective_values_nlgcg = [exp_nlgcg.j(u, c) for u, c in zip(us_nlgcg, cs_nlgcg)]
        if objective_values_nlgcg[-1] - optimum < 1e-5:
            nlgcg_converged += 1
        local_residuals = adapt_time(
            times_nlgcg,
            [obj - optimum for obj in objective_values_nlgcg],
            frame=frame_size,
            resolution=resolution,
        )
        local_supports = adapt_time(
            times_nlgcg,
            supports_nlgcg,
            frame=frame_size,
            resolution=resolution,
        )
        nlgcg_residuals.append(local_residuals)
        nlgcg_supports_time.append(local_supports)
        u_opt = us_nlgcg[-1]
        c_opt = cs_nlgcg[-1]

    logging.info(f"NLGCG converged in {(nlgcg_converged/Nrun)*100}% of cases.")

    nlgcg_residuals_mean = np.mean(bring_to_same_length(nlgcg_residuals), axis=0)
    nlgcg_supports_mean = np.mean(bring_to_same_length(nlgcg_supports), axis=0)
    nlgcg_supports_time_mean = np.mean(
        bring_to_same_length(nlgcg_supports_time), axis=0
    )
    nlgcg_supports_std = np.std(bring_to_same_length(nlgcg_supports), axis=0)

    # CPGD Stochastic
    particle_residuals = []
    particle_supports = []
    particle_converged = 0
    for i in range(Nrun):
        logging.info(f"Processing CPGD (trial {i+1})")

        try:
            filename = f"{results_dir}/particle_{i}.pkl"
            with open(filename, "rb") as file:
                us_particle, cs_particle, times_particle = pickle.load(file)
        except FileNotFoundError:
            text_bit = filename.split("/")[-1].split(".")[0]
            algo_name = text_bit.split("_")[0]
            run_number = text_bit.split("_")[1]
            logging.error(
                f"Run {run_number} of algorithm {algo_name} not found. Use --run_experiments to generate results."
            )
            return

        supports_particle = [len(u.coefficients) for u in us_particle]
        objective_values_particle = [
            exp_nlgcg.j(u, c) for u, c in zip(us_particle, cs_particle)
        ]
        if objective_values_particle[-1] - optimum < 1e-5:
            particle_converged += 1
        local_residuals = adapt_time(
            times_particle,
            [obj - optimum for obj in objective_values_particle],
            frame=frame_size,
            resolution=resolution,
        )
        particle_residuals.append(local_residuals)
        particle_supports.append(supports_particle)

    logging.info(f"CPGD converged in {(particle_converged/Nrun)*100}% of cases.")

    particle_residuals_mean = np.mean(bring_to_same_length(particle_residuals), axis=0)
    particle_supports_mean = np.mean(bring_to_same_length(particle_supports), axis=0)
    particle_supports_std = np.std(bring_to_same_length(particle_supports), axis=0)

    # Adaptive refinement
    logging.info("Processing Adaptive refinement")

    try:
        filename = f"{results_dir}/adaptive_0.pkl"
        with open(filename, "rb") as file:
            us_adaptive, cs_adaptive, times_adaptive, actives = pickle.load(file)
    except FileNotFoundError:
        text_bit = filename.split("/")[-1].split(".")[0]
        algo_name = text_bit.split("_")[0]
        run_number = text_bit.split("_")[1]
        logging.error(
            f"Run {run_number} of algorithm {algo_name} not found. Use --run_experiments to generate results."
        )
        return

    supports_adaptive = [len(u.coefficients) for u in us_adaptive]
    objective_values_adaptive = [
        exp_nlgcg.j(u, c) for u, c in zip(us_adaptive, cs_adaptive)
    ]
    residuals_adaptive = adapt_time(
        times_adaptive,
        [obj - optimum for obj in objective_values_adaptive],
        frame=frame_size,
        resolution=resolution,
    )
    supports_adaptive = adapt_time(
        times_adaptive,
        supports_adaptive,
        frame=frame_size,
        resolution=resolution,
    )
    adaptive_converged = objective_values_adaptive[-1] - optimum < 1e-5
    logging.info(f"Adaptive refinement converged: {adaptive_converged}")

    logging.info("Generating plots")

    logging.getLogger().setLevel(logging.WARNING)  # Supress logging

    # Plot residuals
    fig, ax = plt.subplots(figsize=(5, 4))
    names = ["NLGCG", "CPGD", "Adaptive Refinement"]
    styles = ["-", "--", ":"]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for array, name, style, color in zip(
        [nlgcg_residuals_mean, particle_residuals_mean, residuals_adaptive],
        names,
        styles,
        colors,
    ):
        ax.semilogy(
            resolution * np.arange(len(array)), array, style, label=name, color=color
        )
    ax.fill(
        np.hstack(
            (
                resolution * np.arange(len(particle_residuals_mean)),
                resolution * np.arange(len(particle_residuals_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.max(bring_to_same_length(particle_residuals), axis=0),
                np.min(bring_to_same_length(particle_residuals), axis=0)[::-1],
            )
        ),
        "tab:orange",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                resolution * np.arange(len(nlgcg_residuals_mean)),
                resolution * np.arange(len(nlgcg_residuals_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.max(bring_to_same_length(nlgcg_residuals), axis=0),
                np.min(bring_to_same_length(nlgcg_residuals), axis=0)[::-1],
            )
        ),
        "tab:blue",
        alpha=0.3,
    )
    plt.ylabel("Objective residual")
    plt.xlabel("Time (s)")
    plt.ylim(1e-10, 100)
    # plt.xlim(0, 100)
    ax.legend()
    plt.savefig(results_dir / "residuals.png", bbox_inches="tight")
    plt.close()

    # Plot supports
    fig, ax = plt.subplots(figsize=(5, 4))
    names = ["NLGCG", "CPGD", "Adaptive Refinement"]
    styles = ["-", "--", ":"]
    for array, name, style, color in zip(
        [nlgcg_supports_time_mean, particle_supports_mean, supports_adaptive],
        names,
        styles,
        colors,
    ):
        ax.plot(
            resolution * np.arange(len(array)), array, style, label=name, color=color
        )
    ax.fill(
        np.hstack(
            (
                resolution * np.arange(len(particle_supports_mean)),
                resolution * np.arange(len(particle_supports_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.max(bring_to_same_length(particle_supports), axis=0),
                np.min(bring_to_same_length(particle_supports), axis=0)[::-1],
            )
        ),
        "tab:orange",
        alpha=0.3,
    )
    ax.fill(
        np.hstack(
            (
                resolution * np.arange(len(nlgcg_supports_time_mean)),
                resolution * np.arange(len(nlgcg_supports_time_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.max(bring_to_same_length(nlgcg_supports_time), axis=0),
                np.min(bring_to_same_length(nlgcg_supports_time), axis=0)[::-1],
            )
        ),
        "tab:blue",
        alpha=0.3,
    )
    plt.ylabel("Support points")
    plt.xlabel("Time (s)")
    # plt.xlim(0, 100)
    ax.legend()
    plt.savefig(results_dir / "supports.png", bbox_inches="tight")
    plt.close()

    # Plot number of coefficients to optimize
    fig, ax = plt.subplots(figsize=(5, 4))
    names = ["NLGCG", "Adaptive Refinement"]
    styles = ["-", ":"]
    colors = ["tab:blue", "tab:green"]
    for array, name, style, color in zip(
        [nlgcg_supports_mean, actives], names, styles, colors
    ):
        ax.plot(np.arange(len(array)), array, style, label=name, color=color)
    ax.fill(
        np.hstack(
            (
                np.arange(len(nlgcg_supports_mean)),
                np.arange(len(nlgcg_supports_mean))[::-1],
            )
        ),
        np.hstack(
            (
                np.max(bring_to_same_length(nlgcg_supports), axis=0),
                np.min(bring_to_same_length(nlgcg_supports), axis=0)[::-1],
            )
        ),
        "tab:blue",
        alpha=0.3,
    )
    plt.ylabel("Number of coefficients to optimize")
    plt.xlabel("Iterations")
    # plt.ylim(1e-12, 100);
    # plt.xlim(0, 100);
    ax.legend()
    plt.savefig(results_dir / "coefficients.png", bbox_inches="tight")
    plt.close()

    # Plot optimal/true support and dual variable
    a = np.arange(Omega[0][0], Omega[0][1], 0.001)
    p_u = p(u_opt, c_opt)
    vals = p_u(a)
    plt.figure(figsize=(5, 4))
    plt.plot(a, vals)
    plt.axvline(x=-1, linestyle="-", c="r", label="Support")
    plt.axvline(x=-1, linestyle="-", c="g", label="Truth")
    for i, pos in enumerate(u_opt.support):
        ymax = 0.5 + (
            u_opt.coefficients[i] * alpha * 0.25 + 0.05 * np.sign(u_opt.coefficients[i])
        )
        plt.axvline(x=pos, ymin=0.5, ymax=ymax, linestyle="-", c="r")
    for point, weight in zip(true_sources, true_weights):
        ymax = 0.5 + (weight * alpha * 0.25 + 0.05 * np.sign(weight))
        plt.axvline(x=point, ymin=0.5, ymax=ymax, alpha=0.5, linestyle="-", c="g")
    plt.xlabel("Frequency")
    plt.ylim(-alpha * 1.1, alpha * 1.1)
    plt.xlim(0, 20)
    plt.legend()
    plt.savefig(results_dir / "sources.png", bbox_inches="tight")
    plt.close()

    def signal(x, sources, weights, c):
        # Input is 2D array of shape (number of points, Omega dimension)
        weighted_signal = c * np.ones(x.shape)
        for point, weight in zip(sources, weights):
            weighted_signal += weight * np.sin(2 * np.pi * point * x).flatten()
        return weighted_signal

    # Plot the measured signal
    a = np.arange(0, 1, 0.001)
    true_signal = signal(a, true_sources, true_weights, 0.0)
    plt.figure(figsize=(5, 4))
    plt.plot(a, true_signal)
    plt.xlabel("Time")
    plt.savefig(results_dir / "signal.png", bbox_inches="tight")
    plt.close()

    # Plot reconstruction error
    a = np.arange(0, 1, 0.001)
    predicted_signal = signal(a, u_opt.support, u_opt.coefficients, c_opt)
    error = true_signal - predicted_signal
    logging.error(
        f"Signal reconstruction error L2: {np.linalg.norm(error)/np.sqrt(len(a))}, Linf: {np.max(np.abs(error))}"
    )
    plt.figure(figsize=(5, 4))
    plt.plot(a, np.abs(true_signal - predicted_signal))
    plt.xlabel("Time")
    plt.savefig(results_dir / "signal_error.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--Nrun", type=int, default=10, help="Number runs of stochastic methods"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/signal_processing",
        help="Directory for plots",
    )
    parser.add_argument(
        "--particle_matrix",
        action="store_true",
        help="Generate a particle matrix plot instead of algorithm comparison",
    )
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        help="Extensive logging",
    )
    parser.add_argument(
        "--run_experiments",
        action=argparse.BooleanOptionalAction,
        help="Run all experiments",
    )

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.particle_matrix:
        create_particle_matrix(log_results=args.verbose)
    else:
        create_plots(
            Nrun=args.Nrun,
            log_results=args.verbose,
            run_experiments=args.run_experiments,
        )
