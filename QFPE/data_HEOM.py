import os
os.environ["OMP_NUM_THREADS"]="8"
os.environ["MKL_NUM_THREADS"]="8"
os.environ["OPENBLAS_NUM_THREADS"]="8"

import qutip_funcs
import params

import numpy as np
import pickle

def main():
    times = np.linspace(0, 40, 201)
    param_names = ["1Cc"]
    for param_name in param_names:
        rho_0 = qutip_funcs.get_initial_condition(param_name[0])
        converged = False
        nsteps = [15000,15000, 15000]
        Nks=[3,3,3]
        max_depths = [12, 5, 16]
        i = 0
        while not converged and i < len(max_depths):
            print(f"attempting Nk = {Nks[i]}, max_depth = {max_depths[i]}, nsteps = {nsteps[i]}")
            solver = qutip_funcs.qutip_solver(nsteps[i], Nks[i], max_depths[i], param_name)
            qutip_funcs.run_solver(times, rho_0, solver, param_name)
            qutip_funcs.calculate_expectations(param_name)
            with open(f"./Data/expectation_values/{param_name}/HEOM/trace", "rb") as file:
                traces = np.asarray(pickle.load(file))
            if max(np.abs(np.imag(traces))) < 1e-6 and max(np.real(traces)) < (1 + 1e-2):
                converged = True
                print(f"converged at i = {i}")
            else:
                print(f"did not converge at i = {i}")
            i += 1
            
            
            
    

if __name__ == "__main__":
    main()
