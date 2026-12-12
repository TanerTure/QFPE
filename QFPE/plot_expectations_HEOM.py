import pickle
import plotting_funcs as plot
import expectations
import params
import numpy as np

def main():
    #param_names = [key for key in params.params if key[0] == "1"]
    #param_names = ["1Bb", "1Bc"]
    param_names = ["1Ca", "1Cb", "1Cc"]
    
    times = np.linspace(0, 40, 201)
    expect_funcs = ["L_squared_error"]
    
    expect_funcs.extend([expect_func.__name__ for expect_func in expectations.expect_funcs[1:6]])
    for name in param_names:
        all_expectations = []
        for func_name in ["HEOM", "GQFPE", "CL"]:
            func_expectations = []
            for expect_name in expect_funcs:
                with open(f"./Data/expectation_values/{name}/{func_name}/{expect_name}", "rb") as f:
                    func_expectations.append(pickle.load(f))
            all_expectations.append(func_expectations)
        plot.plot_expectations_HEOM(times, all_expectations, save_name=f"{name}")
        
        
if __name__ == "__main__":
    main()

#def plot_expectations_HEOM(times, all_expectations, legend=True, loc="lower right", colors = ["C7s", "bo", "gx"],
#        fillstyles=["none", "none", "none"], save_name="test"):