"""
K-means : partition de référence.

Quand l'utiliser : baseline simple et rapide, et la méthode du coude (inertie) pour estimer un nombre de clusters.
Limites : suppose des groupes compacts et de tailles comparables ; il faut fixer k ; assigne TOUS les patients
(pas de notion de bruit). Silhouette et inertie sont directement lisibles sur le graphique d'optimisation.
"""
from sklearn.cluster import KMeans

from BASIQ import ClusterModel


class KMeansModel(ClusterModel):
    name = "kmeans"
    label = "K-means"
    defaults = {"n_clusters": 4, "n_init": 10}
    grid = {"n_clusters": list(range(2, 11))}
    main_hp = "n_clusters"
    criterion = "silhouette"       # attention : la silhouette favorise souvent k=2, lis aussi l'inertie
    soft = False                   # pas de probabilité d'appartenance
    binary = False

    def fit(self, Z, params, rs):
        m = KMeans(n_clusters=params["n_clusters"], n_init=params["n_init"], random_state=rs).fit(Z)
        return m.labels_, None, {"model": m}, "euclidean"