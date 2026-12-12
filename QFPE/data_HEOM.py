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
        Nks=[3,3,5]
        max_depths = [5,20, 50]
        i = 0
        while not converged and i < len(max_depths):
            solver = qutip_funcs.qutip_solver(nsteps[i], Nks[i], max_depths[i], param_name)
            qutip_funcs.run_solver(times, rho_0, solver, param_name)
            qutip_funcs.calculate_expectations(param_name)
            with open(f"./Data/expectation_values/{param_name}/HEOM/trace", "rb") as file:
                traces = np.asarray(pickle.load(file))
            if max(np.abs(np.imag(trace))) < 1e-6 and max(np.real(trace)) < (1 + 1e-2):
                converged = True
            i += 1
            
            
            
    

if __name__ == "__main__":
    main()