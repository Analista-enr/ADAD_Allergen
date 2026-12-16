"""
HDBSCAN : groupes denses, le reste est classé en « bruit » (label -1).

Quand l'utiliser : pour repérer des sous-groupes rares et très spécifiques (ex. un profil mono-sensibilisé),
sans fixer le nombre de clusters.
Limites : sur des données de polysensibilisés (continuum de combinaisons), une grande part des patients finit en
bruit. En haute dimension il fonctionne mal sans réduction (PCA) ou sans agrégation par familles ; c'est pourquoi la
grille explore aussi pca_components.
"""

from sklearn.cluster import HDBSCAN

try:                                    # fichier rangé dans un package (Models/base.py)
    from .BASIQ import ClusterModel
except ImportError:                     # fichiers à plat (Base.py dans le même dossier)
    from BASIQ import ClusterModel
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN


class HDBSCANModel(ClusterModel):
    """
    HDBSCAN : groupes denses, le reste est classé en « bruit » (label -1).

    Quand l'utiliser : pour repérer des sous-groupes rares et très spécifiques
    (ex. un profil mono-sensibilisé), sans fixer le nombre de clusters.
    Limites : sur des données de polysensibilisés (continuum de combinaisons),
    une grande part des patients finit en bruit. En haute dimension il fonctionne
    mal sans réduction (PCA) ou sans agrégation par familles ; c'est pourquoi la
    grille explore aussi pca_components.
    """

    name = "hdbscan"
    label = "HDBSCAN (densité)"
    defaults = {"min_cluster_size": 20, "min_samples": None, "cluster_selection_epsilon": 0.0,
                "cluster_selection_method": "eom", "metric": "euclidean", "alpha": 1.0,
                "max_cluster_size": None, "allow_single_cluster": False}
    grid = {"min_cluster_size": [10, 20, 30, 50],
            "min_samples": [None, 3, 5, 10],
            "cluster_selection_method": ["eom", "leaf"],
            "cluster_selection_epsilon": [0.0, 0.3],
            "pca_components": [None, 10]}              # paramètre de prétraitement, géré par Base
    main_hp = "min_cluster_size"
    criterion = "silhouette_coverage"                  # silhouette x (1 - % bruit) : évite de tout jeter
    soft = True
    binary = False

    def fit(self, Z, params, rs):
        m = HDBSCAN(copy=True, **params).fit(Z)
        return m.labels_, m.probabilities_, {"model": m}, params["metric"]