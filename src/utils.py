import numpy as np
from scipy.sparse.linalg import eigs
from sklearn.decomposition import PCA

from src.defaults import GAIN


def pca(R):
    # Remove the DC component
    X = R - R.mean(axis=1, keepdims=True)

    # Calculate the single value decomposition
    U, S, Vt = np.linalg.svd(X, full_matrices=False)

    # Eigenvectors of X^tX
    components = U

    # Get the projections onto each component
    scores = components.T @ X

    return components, scores, S

def imaginary(gain_vec, W):
    # Diagonal matrix with gain vector along the diagonal %*% W
    M = np.diag(gain_vec) @ W
    eigs = np.linalg.eigvals(M)
    return eigs.imag[eigs.real.argmax()]

def rate_ordered_by_phase(model):
    idxs = np.argsort(np.angle(eigs(model.W, k=1, which="LR", return_eigenvectors=True)[1][:, 0]))
    return model.R.T[idxs]

def sensitivity_test(model):
    N = model.params.N
    d = 0.1
    base_gain = GAIN * np.ones(N)
    pos_mod = np.array([imaginary(base_gain + d * np.eye(N)[i], model.W) for i in range(N)])
    neg_mod = np.array([imaginary(base_gain - d * np.eye(N)[i], model.W) for i in range(N)])
    sensitivity = (pos_mod - neg_mod)
    sensitivity /= np.max(np.abs(sensitivity))
    idx = np.argsort(sensitivity)

    return sensitivity, idx

def get_projection(R_c, pca0):
    return pca0.transform(R_c.T)

def calculate_overlap(R_c, pca0):
    # Get the projection in PC space
    proj = get_projection(R_c, pca0)

    # Calculate overlap
    var_in_0space = np.var(proj, axis=0).sum()
    var_native = np.var(PCA(n_components=3).fit_transform(R_c.T), axis=0).sum()
    return var_in_0space / var_native

def firing_rate_with_tanh(V, V_star, V_max, gain):
    # Get threshold indices
    below = V <= V_star
    above = ~below

    # Calculate firing rate update
    r = np.empty_like(V)
    r[below] = V_star * (1 + np.tanh(gain[below] * (V[below] - V_star) / V_star))
    r[above] = V_star + V_max * np.tanh(gain[above] * (V[above] - V_star) / V_max)
    return r


def firing_rate_with_sig(V, V_star, V_max, gain):
    lin = V_star + V_max / (1.0 + np.exp(-gain * (V - V_star)))

    r = np.clip(lin, 0.0, V_star + V_max)
    return r


def firing_rate_with_relu(V, V_star, V_max, gain):
    r = np.clip(gain * (V - V_star) + V_star, 0.0, V_star + V_max)
    return r
