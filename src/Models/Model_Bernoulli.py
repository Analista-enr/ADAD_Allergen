"""
Mélange de Bernoulli (= analyse en classes latentes, LCA) : le modèle le plus adapté à des profils de sensibilisation.

Principe : chaque patient est décrit par des 0/1 (positif / négatif à chaque molécule ou famille). On suppose que
la cohorte est un mélange de k « classes » ; dans chaque classe, chaque molécule a sa propre probabilité d'être
positive. Chaque classe se lit donc comme un profil de co-sensibilisation (ex. « bouleau + pomme + noisette »).

Avantages : classe TOUS les patients (même les polysensibilisés), donne une probabilité d'appartenance, et le BIC
aide à choisir k. Base prépare automatiquement les données en 0/1 (binary = True).
Limites : perd le niveau d'IgE (positif/négatif seulement) ; suppose les molécules indépendantes au sein d'une
classe. Utilise de préférence des familles de molécules (Base(..., families=...)) pour limiter la redondance.
Si une classe se vide pendant l'EM, le nombre de clusters obtenu (k) est inférieur à n_clusters.
"""
try:                                    # fichier rangé dans un package (Models/base.py)
    from .BASIQ import ClusterModel
except ImportError:                     # fichiers à plat (Base.py dans le même dossier)
    from BASIQ import ClusterModel

import numpy as np


class LCAModel(ClusterModel):
    """
    Bernoulli (LCA) : mixture latente binaire, chaque patient appartient à une classe
    définie par sa probabilité de positivité à chaque molécule (theta).

    Quand l'utiliser : sur des données binarisées (BINARY = True), quand on cherche des
    profils typiques « oui/non » plutôt que des niveaux d'IgE continus.
    Limites : perd l'intensité des sensibilisations (seuil à 0.5) ; le nombre de classes
    se choisit au BIC, qui peut privilégier des classes très petites.
    """

    name = "lca"
    label = "Bernoulli (LCA)"
    defaults = {"n_clusters": 4, "n_init": 5, "max_iter": 200, "smoothing": 1.0}
    grid = {"n_clusters": list(range(2, 21))}
    main_hp = "n_clusters"
    criterion = "bic"
    soft = True
    binary = False

    @staticmethod
    def _estep(B, theta, pi):
        logp = B @ np.log(theta).T + (1 - B) @ np.log1p(-theta).T + np.log(pi)
        mx = logp.max(1, keepdims=True)
        lse = mx + np.log(np.exp(logp - mx).sum(1, keepdims=True))
        return np.exp(logp - lse), float(lse.sum())

    def fit(self, Z, params, rs):
        """EM avec plusieurs initialisations ; on garde la meilleure vraisemblance."""
        B = (Z > 0.5).astype(float)
        n, d = B.shape
        k, a = params["n_clusters"], params["smoothing"]
        rng = np.random.default_rng(rs)
        best = None
        for _ in range(params["n_init"]):
            theta = np.clip(0.25 + 0.5 * B[rng.choice(n, k, replace=False)], 1e-3, 1 - 1e-3)
            pi = np.full(k, 1 / k)
            ll_old = -np.inf
            for _ in range(params["max_iter"]):
                resp, ll = self._estep(B, theta, pi)
                Nk = resp.sum(0)
                pi = np.clip(Nk / n, 1e-6, None)
                pi /= pi.sum()
                theta = np.clip((resp.T @ B + a) / (Nk[:, None] + 2 * a), 1e-3, 1 - 1e-3)
                if abs(ll - ll_old) < 1e-7 * abs(ll):
                    break
                ll_old = ll
            resp, ll = self._estep(B, theta, pi)
            if best is None or ll > best[0]:
                best = (ll, theta, pi, resp)
        ll, theta, pi, resp = best
        n_par = k * d + k - 1
        extra = {"theta": theta, "pi": pi, "loglik": ll,
                 "bic": -2 * ll + n_par * np.log(n), "aic": -2 * ll + 2 * n_par}
        return resp.argmax(1), resp.max(1), extra, "euclidean"