import os
os.environ["OMP_NUM_THREADS"]="8"
os.environ["MKL_NUM_THREADS"]="8"
os.environ["OPENBLAS_NUM_THREADS"]="8"

import qutip_funcs
import params


import numpy as np
import pickle
import time


def main():
    times = np.linspace(0, 40, 201)
    param_names = ["1Cc"]
    prev_rho =  pickle.load(open(f"./Data/expectation_values/{param_names[0]}/HEOM/rho", "rb"))[-1] #None
    
    for param_name in param_names:
        rho_0 = qutip_funcs.get_initial_condition(param_name[0])
        converged = [True, False, True]
        Nks=[4,4] #3 ,12
        max_depths = [12, 16]
        Nks = [4, 12]
        max_depths = [12, 16]
        nsteps = [15000,15000, 15000]
        i = 1
        while any(converged) == False and i < len(max_depths):
            t_1 = time.perf_counter()
            os.makedirs(f"./Data/log_files/{param_name}/HEOM", exist_ok= True)
            with open(f"./Data/log_files/{param_name}/HEOM/{Nks[i]}_{max_depths[i]}.txt", "w", encoding="utf-8") as file:
                output = f"attempting Nk = {Nks[i]}, max_depth = {max_depths[i]}, nsteps = {nsteps[i]}\n"
                file.write(output)
            print(output, end=" ")
            solver = qutip_funcs.qutip_solver(nsteps[i], Nks[i], max_depths[i], param_name)
            qutip_funcs.run_solver(times, rho_0, solver, param_name)
            qutip_funcs.calculate_expectations(param_name)
            t_2 = time.perf_counter()
            with open(f"./Data/expectation_values/{param_name}/HEOM/rho", "rb") as file:
                rhos = pickle.load(file)
            if prev_rho is not None:
                err =(np.linalg.norm(rhos[-1] - prev_rho)) /np.linalg.norm(rhos[-1])
                print(np.linalg.norm(rhos[-1]))
                print(np.linalg.norm(rhos[-1] - prev_rho))
                for j, params in enumerate([nsteps, Nks, max_depths]):
                    if params[i] - params[i - 1] > 0:
                        if err < 0.02 : converged[j] = True
                #converged = True if (err < .02) else False
                with open(f"./Data/log_files/{param_name}/HEOM/{Nks[i]}_{max_depths[i]}.txt", "a", encoding="utf-8") as file:
                    output = f"Convergence is {converged}; error was {err}\n"
                    file.write(output)
                print(output, end=" ")
            with open(f"./Data/log_files/{param_name}/HEOM/{Nks[i]}_{max_depths[i]}.txt", "a", encoding="utf-8") as file:
                output = f"Time taken was {t_2-t_1}\n"
                file.write(output)
            print(output, end=" ")
            #with open(f"./Data/expectation_values/{param_name}/HEOM/trace", "rb") as file:
            #    traces = np.asarray(pickle.load(file))
            #if max(np.abs(np.imag(traces))) < 1e-6 and max(np.real(traces)) < (1 + 1e-2):
            #    converged = True
            #    print(f"converged at i = {i}")
            #else:
            #    print(f"did not converge at i = {i}")
            prev_rho = rhos[-1]
            i += 1
            
            
            
    

if __name__ == "__main__":
    main()
