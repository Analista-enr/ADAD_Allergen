import numpy as np
from sklearn.decomposition import NMF

LABEL = "NMF"
DEFAULT_HPARAMS = {
    "n_components": 5,
    "init": "nndsvda",
    "solver": "cd",
    "beta_loss": "frobenius",
    "max_iter": 500,
    "alpha_W": 0.0,
    "alpha_H": "same",
    "l1_ratio": 0.0,
}
GRID = {
    "n_components":[1,5,10,50],
    "beta_loss": ["frobenius", "kullback-leibler"],
    "alpha_W": [0.0, 0.1, 0.5],
    "l1_ratio": [0.0, 0.5, 1.0],
}
MAIN_HP = "n_components"
CRITERION = "silhouette"  # NMF ne produit pas de bruit (-1), donc silhouette classique
SOFT = True
BINARY = False


def fit(Z, params, rs):
    p = params.copy()
    # kullback-leibler nécessite obligatoirement le solver Multiplicative Update ('mu')
    if p.get("beta_loss") == "kullback-leibler":
        p["solver"] = "mu"

    # NMF exige une matrice strictement non négative (X >= 0)
    Z_non_neg = np.maximum(Z, 0)  # ou Z - Z.min() si Z est centrée (ex. : après StandardScaler)

    m = NMF(random_state=rs, **p)
    W = m.fit_transform(Z_non_neg)

    # Attribution du cluster : indice de la composante au poids le plus fort
    labels = np.argmax(W, axis=1)

    # Probabilités souples : normalisation des poids de chaque échantillon (somme = 1)
    row_sums = W.sum(axis=1, keepdims=True)
    probs_matrix = np.divide(W, row_sums, out=np.zeros_like(W), where=row_sums > 0)
    probs = probs_matrix.max(axis=1)  # probabilité associée au cluster retenu

    return labels, probs, {"model": m, "W": W, "H": m.components_}, "euclidean"
