import numpy as np

m = 1
hbar = 1
w = 1

def H(n=100):
    matrix = np.zeros((n,n), dtype=np.complex128)
    for i in range(n):
        matrix[i,i] = hbar*w *(i + 0.5)
    return matrix
    

def a(n=100):
    matrix = np.zeros((n, n), dtype=np.complex128)
    for i in range(n - 1):
        matrix[i, i + 1] = np.sqrt(i + 1)
    return matrix


def a_dagger(n=100):
    matrix = np.zeros((n, n), dtype=np.complex128)
    for i in range(n - 1):
        matrix[i + 1, i] = np.sqrt(i + 1)
    return matrix
    
def x(n=100):
    matrix = np.sqrt(hbar / m / w / 2) * (a(n=n) + a_dagger(n=n))
    return matrix

def p(n=100):
    matrix = -1j * (a(n=n) - a_dagger(n=n)) * np.sqrt(m * hbar * w / 2)
    return matrix