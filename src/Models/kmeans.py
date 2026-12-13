"""
K-means : partition de référence.

Quand l'utiliser : baseline simple et rapide, et la méthode du coude (inertie) pour estimer un nombre de clusters.
Limites : suppose des groupes compacts et de tailles comparables ; il faut fixer k ; assigne TOUS les patients
(pas de notion de bruit). Silhouette et inertie sont directement lisibles sur le graphique d'optimisation.
"""
# kmeans.py — plus aucun import de BASIQ
import numpy as np
from sklearn.cluster import KMeans

LABEL = "K-Means"
DEFAULT_HPARAMS = {"n_clusters": 4, "n_init": 10, "max_iter": 300}   # tes anciens defaults
GRID = {"n_clusters": list(range(2, 16))}                            # ton ancienne grille
MAIN_HP = "n_clusters"
CRITERION = "silhouette"
SOFT = False
BINARY = False


def fit(Z, params, rs):
    m = KMeans(n_clusters=params["n_clusters"], n_init=params["n_init"],
               max_iter=params["max_iter"], random_state=rs).fit(Z)
    return m.labels_, None, {"model": m}, "euclidean"