"""
NMF (factorisation en matrices non négatives) : « programmes » de sensibilisation qui se superposent.

Principe : la matrice patients x molécules (IgE, >= 0) est approchée par W x H.
  H (programmes x molécules) : quelles molécules montent ensemble  -> la « signature » d'un programme
  W (patients x programmes)  : combien chaque patient exprime chaque programme (un patient peut en cumuler plusieurs)
Contrairement à une partition (K-means, LCA), un patient polysensibilisé n'est pas forcé dans UNE classe :
il est décrit par un mélange de programmes. C'est le modèle le plus fidèle à la réactivité croisée et à la
co-sensibilisation.

Précédent dans la littérature : Kim et al., Allergol Int 2026 (45 065 patients, 35 allergènes, valeurs IgE en classes
0-6, k = 4 : signatures acariens / graminées-herbacées / animaux / arbres, reliées à l'asthme, la rhinite et la
dermatite par régression logistique).

Dans Base, les patients sont rattachés à leur programme dominant (pour la carte, les tailles et les profils), et
les poids complets sont disponibles : b.weights() (part de chaque programme par patient, à croiser avec la clinique).
  - « bruit » (-1) = patients sans aucun signal (aucune valeur > 0) : rattachés à aucun programme.
  - le nombre de clusters affiché est le nombre de programmes qui dominent au moins un patient.

Choix de k : pas de critère unique fiable. La règle appliquée (modifiable : min_gain) est celle du coude :
on garde le plus petit k dont l'ajout d'un programme supplémentaire apporte moins de `min_gain` (2 points) de
variance expliquée. À confirmer avec la stabilité et l'interprétabilité des programmes.

Données : valeurs >= 0 (log10(1+x) ou binaire). Base impose scale=False et pca_components=None.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF

try:                                    # fichier rangé dans un package (Models/base.py)
    from .BASIQ import ClusterModel
except ImportError:                     # fichiers à plat (Base.py dans le même dossier)
    from BASIQ import ClusterModel


class NMFModel(ClusterModel):
    name = "nmf"
    label = "NMF (programmes)"
    defaults = {"n_components": 4, "init": "nndsvda", "beta_loss": "frobenius", "l1_ratio": 0.0,
                "alpha_W": 0.0, "max_iter": 5000, "min_signal": 0.0}
    grid = {"n_components": list(range(2, 20)),
            "l1_ratio": [0,0.2,0.4,0.6,0.8,1],
            "alpha_W": [0,0.001,0.01,0.1,1,10]}
    main_hp = "n_components"
    criterion = "silhouette"            # sert au classement ; le choix final suit la règle du coude (select)
    soft = True
    binary = False
    nonneg = True
    plot_metrics = ["evar", "recon_err", "silhouette", "davies_bouldin", "min_cluster_pct"]
    min_gain = 0.02                     # gain minimal de variance expliquée pour justifier un programme de plus

    def fit(self, Z, params, rs):
        if Z.min() < 0:
            raise ValueError("NMF exige des données >= 0 (scale=False, pca_components=None).")
        beta = params["beta_loss"]
        m = NMF(n_components=params["n_components"], init=params["init"], solver="cd" if beta == "frobenius" else "mu",
                beta_loss=beta, l1_ratio=params["l1_ratio"], alpha_W=params["alpha_W"],
                max_iter=params["max_iter"], random_state=rs)
        W = m.fit_transform(Z)
        H = m.components_

        # mise à l'échelle : H en lignes de somme 1, W en « unités de signal » -> programmes comparables entre eux
        scale = np.maximum(H.sum(1), 1e-12)
        Wn, Hn = W * scale, H / scale[:, None]
        total = Wn.sum(1)
        share = Wn / np.where(total[:, None] > 0, total[:, None], 1.0)

        labels = share.argmax(1)
        labels[total <= params["min_signal"]] = -1                  # aucun signal -> bruit
        proba = np.where(labels >= 0, share.max(1), 0.0)

        resid = ((Z - W @ H) ** 2).sum()
        extra = {"H": Hn, "share": share, "total": total, "model": m,
                 "recon_err": float(np.sqrt(resid / max((Z ** 2).sum(), 1e-12))),
                 "evar": float(1 - resid / max(((Z - Z.mean(0)) ** 2).sum(), 1e-12))}
        return labels, proba, extra, "euclidean"

    def select(self, results: pd.DataFrame, main_hp: str):
        """Plus petit k dont l'ajout d'un programme apporte < min_gain de variance expliquée."""
        ok = results[results["valide"] & results["evar"].notna()].copy()
        if ok.empty:
            return None
        ok["_k"] = pd.to_numeric(ok[main_hp], errors="coerce")
        best = ok.sort_values("evar").groupby("_k").tail(1).sort_values("_k")
        ks, ev, idx = best["_k"].to_numpy(), best["evar"].to_numpy(), best.index
        for i in range(len(ks) - 1):
            if ev[i + 1] - ev[i] < self.min_gain:
                return idx[i]
        return idx[-1]