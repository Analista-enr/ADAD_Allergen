from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Data_Process import Vulcain
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid", context="notebook")


@dataclass
class HDBSCANResult:
    """Résultat d'un clustering (stocké dans Neptune.results[puce])."""

    key: str
    labels: pd.Series  # -1 = bruit
    probabilities: pd.Series  # force d'appartenance (0 pour le bruit)
    summary: pd.DataFrame  # taille, %, proba moyenne par cluster
    profile: pd.DataFrame  # moyenne par cluster, valeurs d'origine
    zprofile: pd.DataFrame  # moyenne par cluster, z-score (log)
    top_features: dict  # variables les plus distinctives par cluster
    metrics: dict  # n_clusters, % bruit, silhouette
    params: dict
    features: list
    model: HDBSCAN = field(repr=False, default=None)
    embedding: np.ndarray = field(repr=False, default=None)
    X2d: np.ndarray = field(repr=False, default=None)


class Neptune:
    # colonnes qui ne sont pas des mesures d'IgE : exclues du clustering
    NON_MOLECULES_PREFIX = ("cofacteur",)
    NON_MOLECULES = ("Age_of_onsets", "Skin_Symptoms", "Sensitization", "Gender")

    DEFAULT_GRID = {
        "min_cluster_size": [10, 20, 30, 50, 80],
        "min_samples": [None, 1, 3, 5, 10],
        "cluster_selection_epsilon": [0.0, 0.3, 0.6],
        "cluster_selection_method": ["eom", "leaf"],
        "pca_components": [None, 10, 0.9],
    }

    def __init__(self):
        self.dfs = Vulcain().chip_dict
        self.KEY = "ISAC_V2"
        self.results: dict[str, HDBSCANResult] = {}  # un résultat par puce
        self.opt_results: dict[str, pd.DataFrame] = {}  # tableau des essais par puce
        self.best_params: dict[str, dict] = {}  # meilleurs HP par puce

    # ------------------------------------------------------------------ #
    # Données
    # ------------------------------------------------------------------ #
    def get_data(
        self,
        key: str | None = None,
        exclude: list | None = None,
        columns: list | None = None,
    ) -> pd.DataFrame:
        """DataFrame numérique des seules molécules de la puce `key` (défaut : self.KEY).

        `exclude` : colonnes supplémentaires à retirer (ex. les extraits ALEX : Dau_c, Cyn_d...).
        """
        df = self.dfs[key or self.KEY]
        if (
            columns is not None
        ):  # liste blanche explicite : prioritaire sur tout le reste
            return df[list(columns)].apply(pd.to_numeric, errors="coerce")
        exclude = set(exclude or [])
        cols = [
            c
            for c in df.columns
            if c not in self.NON_MOLECULES
            and c not in exclude
            and not str(c).startswith(self.NON_MOLECULES_PREFIX)
        ]
        return df[cols].apply(pd.to_numeric, errors="coerce")  # texte -> NaN

    @staticmethod
    def _prepare(df, log_transform, nan_strategy, scale, pca_components):
        X = df.copy()
        if nan_strategy == "zero":
            X = X.fillna(0)
        elif nan_strategy == "median":
            X = X.fillna(X.median())
        elif nan_strategy == "drop":
            X = X.dropna()
        else:
            raise ValueError("nan_strategy ∈ {'zero','median','drop'}")

        X = X.loc[:, X.std() > 0]  # colonnes constantes inutiles
        X_raw = X.copy()
        if log_transform:
            X = np.log10(1 + X.clip(lower=0))
        Z = StandardScaler().fit_transform(X) if scale else X.to_numpy(float)
        if (
            pca_components is not None
        ):  # int = nb de composantes ; float = variance expliquée
            Z = PCA(n_components=pca_components, random_state=0).fit_transform(Z)
        return X_raw, Z

    # ------------------------------------------------------------------ #
    # Entraînement
    # ------------------------------------------------------------------ #
    def model_test(
        self,
        key: str | None = None,
        exclude: list | None = None,
        columns: list | None = None,  # liste blanche de colonnes (molécules uniquement)
        # --- hyperparamètres HDBSCAN ---
        min_cluster_size: int = 20,
        min_samples: int | None = None,
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: str = "eom",  # "eom" ou "leaf"
        metric: str = "euclidean",
        alpha: float = 1.0,
        max_cluster_size: int | None = None,
        allow_single_cluster: bool = False,
        # --- prétraitement ---
        log_transform: bool = True,
        nan_strategy: str = "zero",  # 'zero' | 'median' | 'drop'
        scale: bool = True,
        pca_components: int | float | None = None,
        # --- sorties ---
        plot: bool = True,
        store: bool = True,  # False : ne pas écraser self.results (utilisé par optimize)
        n_top_features: int = 5,
        random_state: int = 0,
    ) -> HDBSCANResult:
        """
        Entraînement d'un HDBSCAN sur la puce `key` (défaut : self.KEY).
        Le résultat est stocké dans self.results[key].
        """
        key = key or self.KEY
        X_raw, Z = self._prepare(
            self.get_data(key, exclude, columns),
            log_transform,
            nan_strategy,
            scale,
            pca_components,
        )

        params = dict(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=cluster_selection_epsilon,
            cluster_selection_method=cluster_selection_method,
            metric=metric,
            alpha=alpha,
            max_cluster_size=max_cluster_size,
            allow_single_cluster=allow_single_cluster,
        )
        model = HDBSCAN(copy=True, **params).fit(Z)

        X2d = (
            PCA(n_components=2, random_state=random_state).fit_transform(Z)
            if Z.shape[1] > 2
            else Z
        )
        res = HDBSCANResult(
            key=key,
            labels=pd.Series(model.labels_, index=X_raw.index, name="cluster"),
            probabilities=pd.Series(
                model.probabilities_, index=X_raw.index, name="proba"
            ),
            summary=None,
            profile=None,
            zprofile=None,
            top_features=None,
            metrics=None,
            params=params,
            features=list(X_raw.columns),
            model=model,
            embedding=Z,
            X2d=X2d,
        )
        self._summarize(res, X_raw, n_top_features)
        if store:
            self.results[key] = res

        if plot:
            self.plot_clusters(key)
        return res

    # ------------------------------------------------------------------ #
    # Synthèse
    # ------------------------------------------------------------------ #
    @staticmethod
    def _summarize(res: HDBSCANResult, X_raw: pd.DataFrame, n_top: int):
        labels, proba = res.labels, res.probabilities
        name = lambda i: "bruit" if i == -1 else f"C{i}"

        summary = (
            pd.DataFrame({"cluster": labels, "proba": proba})
            .groupby("cluster")
            .agg(taille=("proba", "size"), proba_moy=("proba", "mean"))
        )
        summary["pct"] = 100 * summary["taille"] / len(labels)
        summary = summary[["taille", "pct", "proba_moy"]].round(2)
        summary.index = [name(i) for i in summary.index]

        profile = X_raw.groupby(labels).mean()
        Xl = np.log10(1 + X_raw.clip(lower=0))
        zprofile = ((Xl - Xl.mean()) / Xl.std()).groupby(labels).mean()
        profile.index = [name(i) for i in profile.index]
        zprofile.index = [name(i) for i in zprofile.index]

        top = {
            c: zprofile.loc[c].sort_values(ascending=False).head(n_top).round(2)
            for c in zprofile.index
            if c != "bruit"
        }

        mask = labels.to_numpy() != -1
        n_clusters = len(set(labels[mask]))
        metrics = {
            "n_clusters": n_clusters,
            "n_bruit": int((~mask).sum()),
            "pct_bruit": round(float(100 * (~mask).mean()), 2),
            "silhouette": np.nan,
        }
        if n_clusters >= 2 and mask.sum() > n_clusters:
            metrics["silhouette"] = round(
                float(silhouette_score(res.embedding[mask], labels[mask])), 3
            )

        res.summary, res.profile, res.zprofile = summary, profile, zprofile
        res.top_features, res.metrics = top, metrics

    def print_summary(self, key: str | None = None):
        res = self.results[key or self.KEY]
        print(
            f"[{res.key}] paramètres :",
            {k: v for k, v in res.params.items() if v is not None},
        )
        print("Métriques :", res.metrics, "\n")
        print(res.summary, "\n")
        for c, s in res.top_features.items():
            print(f"{c} -> " + ", ".join(f"{k} ({v:+.2f})" for k, v in s.items()))

    # ------------------------------------------------------------------ #
    # Visualisation
    # ------------------------------------------------------------------ #
    def plot_clusters(
        self, key: str | None = None, max_features: int = 30, figsize=(16, 10)
    ):
        res = self.results[key or self.KEY]
        names = np.array(["bruit" if l == -1 else f"C{l}" for l in res.labels])
        clusters = sorted(set(names) - {"bruit"}, key=lambda s: int(s[1:]))
        palette = dict(zip(clusters, sns.color_palette("Set2", max(len(clusters), 3))))
        palette["bruit"] = "#BBBBBB"

        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])

        ax = fig.add_subplot(gs[0, :2])  # projection 2D
        noise = names == "bruit"
        ax.scatter(
            *res.X2d[noise, :2].T, c=palette["bruit"], s=12, alpha=0.5, label="bruit"
        )
        for c in clusters:
            m = names == c
            ax.scatter(
                *res.X2d[m, :2].T,
                c=[palette[c]],
                s=14 + 40 * res.probabilities[m],
                alpha=0.8,
                edgecolor="white",
                linewidth=0.3,
                label=f"{c} (n={m.sum()})",
            )
        ax.set(
            title="Projection 2D (PCA) — taille du point = force d'appartenance",
            xlabel="Axe 1",
            ylabel="Axe 2",
        )
        ax.legend(frameon=True)

        ax = fig.add_subplot(gs[0, 2])  # tailles
        s = res.summary
        sns.barplot(
            x=s.index, y=s["taille"], hue=s.index, palette=palette, legend=False, ax=ax
        )
        for i, (t, p) in enumerate(zip(s["taille"], s["pct"])):
            ax.text(i, t, f"{p:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.set(title="Taille des clusters", xlabel="", ylabel="Patients")

        ax = fig.add_subplot(gs[1, :])  # heatmap des profils
        z = res.zprofile
        keep = (
            z.drop(index="bruit", errors="ignore")
            .var()
            .sort_values(ascending=False)
            .head(max_features)
            .index
        )
        sns.heatmap(
            z[keep],
            cmap="vlag",
            center=0,
            annot=len(keep) <= 15,
            fmt=".1f",
            cbar_kws={"label": "z-score moyen (log)"},
            ax=ax,
        )
        ax.set(
            title=f"Profil des clusters — {len(keep)} variables les plus discriminantes",
            xlabel="",
            ylabel="",
        )
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right")

        m = res.metrics
        fig.suptitle(
            f"{res.key} — HDBSCAN : {m['n_clusters']} clusters | "
            f"bruit {m['pct_bruit']}% | silhouette {m['silhouette']}",
            fontweight="bold",
            y=1.0,
        )
        fig.tight_layout()
        plt.show()
        return fig

    # ------------------------------------------------------------------ #
    # Optimisation des hyperparamètres
    # ------------------------------------------------------------------ #
    def optimize(
        self,
        key: str | None = None,
        exclude: list | None = None,
        columns: list | None = None,
        param_grid: dict | None = None,
        n_iter: int
        | None = None,  # None = grille complète ; sinon n tirages aléatoires
        max_noise: float = 1,
        min_clusters: int = 2,
        max_clusters: int = 15,
        alpha_noise: float = 1.0,
        fixed: dict
        | None = None,  # paramètres de model_test non explorés (log_transform...)
        random_state: int = 0,
        verbose: bool = True,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Score = silhouette (hors bruit) x (1 - alpha_noise x %bruit), sous contraintes
        (nb de clusters, bruit max). Stocke le tableau dans self.opt_results[key]
        et les meilleurs HP dans self.best_params[key].
        """
        key = key or self.KEY
        grid = param_grid or self.DEFAULT_GRID
        fixed = fixed or {}
        keys = list(grid)
        combos = list(itertools.product(*grid.values()))
        if n_iter is not None and n_iter < len(combos):
            rng = np.random.default_rng(random_state)
            combos = [combos[i] for i in rng.choice(len(combos), n_iter, replace=False)]
        if verbose:
            print(f"[{key}] {len(combos)} combinaisons à tester")

        rows = []
        for i, combo in enumerate(combos, 1):
            p = dict(zip(keys, combo))
            try:
                r = self.model_test(
                    key=key,
                    exclude=exclude,
                    columns=columns,
                    plot=False,
                    store=False,
                    random_state=random_state,
                    **{**fixed, **p},
                )
                m = r.metrics
                valid = (
                    min_clusters <= m["n_clusters"] <= max_clusters
                    and m["pct_bruit"] / 100 <= max_noise
                    and not np.isnan(m["silhouette"])
                )
                score = (
                    m["silhouette"] * (1 - alpha_noise * m["pct_bruit"] / 100)
                    if valid
                    else np.nan
                )
                rows.append(
                    {
                        **p,
                        "n_clusters": m["n_clusters"],
                        "pct_bruit": m["pct_bruit"],
                        "silhouette": m["silhouette"],
                        "score": score,
                    }
                )
            except Exception as e:  # combinaison invalide
                rows.append(
                    {
                        **p,
                        "n_clusters": np.nan,
                        "pct_bruit": np.nan,
                        "silhouette": np.nan,
                        "score": np.nan,
                        "erreur": str(e)[:60],
                    }
                )
            if verbose and i % 10 == 0:
                print(f"  {i}/{len(combos)}")

        results = (
            pd.DataFrame(rows)
            .sort_values("score", ascending=False, na_position="last")
            .reset_index(drop=True)
        )
        self.opt_results[key] = (
            results  # sauvegardé AVANT toute erreur, pour inspection
        )
        if results["score"].notna().sum() == 0:
            cols = [
                c for c in ("n_clusters", "pct_bruit", "silhouette") if c in results
            ]
            print(
                f"[{key}] Aucune combinaison valide. Meilleurs essais par % de bruit :"
            )
            print(results.sort_values("pct_bruit").head(5)[keys + cols].to_string())
            if "erreur" in results:
                print("Erreurs rencontrées :", results["erreur"].dropna().unique()[:3])
            raise RuntimeError(
                "Aucune combinaison ne respecte les contraintes "
                f"(max_noise={max_noise}, clusters {min_clusters}-{max_clusters}). "
                f"Voir n.opt_results['{key}']."
            )

        best = {
            k: (None if pd.isna(v) else v)
            for k, v in results.iloc[0][keys].to_dict().items()
        }
        for k in ("min_cluster_size", "min_samples"):
            if best.get(k) is not None:
                best[k] = int(best[k])
        if (
            isinstance(best.get("pca_components"), float)
            and best["pca_components"] >= 1
        ):
            best["pca_components"] = int(best["pca_components"])

        self.best_params[key] = best
        return results, best

    def plot_optimization(self, key: str | None = None):
        d = self.opt_results[key or self.KEY].dropna(subset=["score"])
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        sns.scatterplot(
            data=d,
            x="pct_bruit",
            y="silhouette",
            hue="n_clusters",
            size="min_cluster_size",
            palette="viridis",
            ax=ax[0],
        )
        ax[0].set(title="Compromis silhouette / bruit", xlabel="% bruit")
        sns.boxplot(data=d, x="min_cluster_size", y="score", ax=ax[1], color="#9ecae1")
        ax[1].set(title="Score selon min_cluster_size")
        fig.tight_layout()
        plt.show()
        return fig

    def fit_best(self, key: str | None = None, **kwargs) -> HDBSCANResult:
        """Relance model_test avec les meilleurs HP trouvés par optimize()."""
        key = key or self.KEY
        return self.model_test(key=key, **{**self.best_params[key], **kwargs})


# if __name__ == "__main__":
#     n = Neptune()
#
#     # 1) un run à la main
#     n.model_test(min_cluster_size=30, min_samples=10)
#     n.print_summary()
#
#     # 2) optimisation, puis run final
#     results, best = n.optimize(n_iter=40)
#     print(results.head(10))
#     n.plot_optimization()
#     n.fit_best()
#     n.print_summary()
#
#     # 3) une autre puce
#     # n.model_test(key="ISAC_V1", min_cluster_size=20)
