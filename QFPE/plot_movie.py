#makes movies
import numpy as np
import os
import pickle

import Hamiltonians as Hams
import movie_funcs

def main():
    param_names = ["1Bb"]
    HEOM = True
    funcs = [Hams.GQFPE,
             Hams.CL,
             #Hams.HEOM,
             Hams.GQFPE_S,
             Hams.GQFPE_SH,
            ]

    func_names = [func.__name__ for func in funcs]
    if HEOM:
        func_names.append("HEOM")
    for param_name in param_names:
        for func_name in func_names:
            with open(f"./Data/expectation_values/{param_name}/{func_name}/rho", "rb") as file:
                rhos = np.asarray(pickle.load(file))[:201,:,:]
            dir_name = f"./Figures/movies/{param_name}/{func_name}"
            os.makedirs(dir_name, exist_ok=True)
            movie_funcs.make_video_complex(rhos, save_name=dir_name+"/rho_coord")
            
            
            
if __name__ == "__main__":
    main()