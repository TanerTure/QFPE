'''
QuTiP helper functions which include creating and running solvers
'''
import expectations
import params
import SHO

import numpy as np
import os
import pickle
import qutip
from qutip.core.environment import DrudeLorentzEnvironment
from qutip.core.environment import system_terminator

def get_initial_condition(initial_condition_name):
    with open(f"./Data/initial_condition/{initial_condition_name}", "rb") as file:
        initial_condition = pickle.load(file)
    rho_0 = qutip.Qobj(initial_condition)
    return rho_0

def qutip_solver(nsteps, Nk, max_depth, param_name):
    '''Creates qutip solver for given hierarchy depth, terms in matsubara expansion, and number of steps'''
    n, w, gamma, w_c, m, T = (params.params[param_name][s] for s in ["n", "w", "gamma", "w_c", "m", "T"])
    Lambda = gamma* m * w_c
    gamma_qutip = w_c
    env = DrudeLorentzEnvironment(T, Lambda , gamma_qutip)
    approx, delta = env.approximate("matsubara", Nk, compute_delta=True)
    Q = qutip.Qobj(-SHO.x(n,w=w, m=m, hbar=1))
    Terminator = system_terminator(Q, delta) 
    H_mat = SHO.H(n, w=w, m=m, hbar=1)
    counter_term = SHO.x(n, w=w, m=m, hbar=1)@SHO.x(n,w=w, m=m, hbar=1) * Lambda
    H_sys = qutip.Qobj(H_mat+counter_term)
    Liouvillian = qutip.liouvillian(H_sys) + Terminator
    
    options = {
        "nsteps" : nsteps
    }
    solver = qutip.solver.heom.HEOMSolver(Liouvillian, (approx, Q), max_depth=max_depth, options=options)
    return solver

def run_solver(times, rho_0, solver, param_name):
    result = solver.run(rho_0, times)
    HEOM_rhos = []
    for rho in result.states:
        HEOM_rhos.append(rho.full())
    os.makedirs(f"./QFPE/QFPE/Data/expectation_values/{param_name}/HEOM", exist_ok=True)
    with open(f"./QFPE/QFPE/Data/expectation_values/{param_name}/HEOM/rho", "wb") as f:
        pickle.dump(HEOM_rhos, f)

def calculate_expectations(param_name):
    '''
    Loads rho and calculates all corresponding expectation values
    '''
    with open(f"./Data/expectation_values/{param_name}/HEOM/rho", "rb") as f:
        HEOM_rhos = pickle.load(f) 
    for expect_func in expectations.expect_funcs:
        expectation_vals = []
        for i in range(len(HEOM_rhos)):
            expectation_vals.append(expect_func(HEOM_rhos[i], **params.params[param_name]))
        with open(f"./Data/expectation_values/{param_name}/HEOM/{expect_func.__name__}", "wb") as f:
            pickle.dump(expectation_vals ,f)
    return