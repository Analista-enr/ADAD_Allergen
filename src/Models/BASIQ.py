"""
Base : récupère un modèle de clustering, l'optimise, et affiche les meilleurs résultats, puce par puce.

    from Base import Base            # ou, si le fichier est dans un package : from Models.base import Base

    Base("kmeans").run()                         # optimise + affiche le meilleur résultat sur TOUTES les puces
    Base("hdbscan", key="ALEX").run()            # une seule puce
    Base("bernoulli", families=FAMILLES).run()   # profils sur des familles de molécules

    b = Base("kmeans", key="ISAC_V2")
    b.optimize()                                 # tableau + évolution des métriques (silhouette, inertie, ...)
    b.show_best()                                # résumé + graphique détaillé du meilleur modèle
    b.fit(n_clusters=5)                          # un essai à la main

Modèles disponibles : "kmeans", "hdbscan", "bernoulli", "nmf" (chacun dans son fichier : Model_*.py).
Pour en ajouter un : créer un fichier avec une classe qui hérite de ClusterModel (voir plus bas),
puis l'ajouter au dictionnaire MODELS.

Résultats :  b.results[puce], b.opt_results[puce], b.best_params[puce], b.summary_table (après run()).
"""
from __future__ import annotations

import importlib
import io
import itertools
import math
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

from Data_Process import Vulcain      # doit être importable depuis la racine du projet

sns.set_theme(style="whitegrid", context="notebook")

DEFAULT_KEY = "ISAC_V2"

# prétraitement (acceptés dans Base(...), dans fit(...), et dans param_grid / fixed de optimize)
PREP_DEFAULTS = dict(representation="log", positivity_threshold=0.3, nan_strategy="zero",
                     scale=False, pca_components=None)

# critère -> +1 : plus haut = mieux | -1 : plus bas = mieux
CRITERIA = {"silhouette": 1, "silhouette_coverage": 1, "calinski_harabasz": 1,
            "davies_bouldin": -1, "bic": -1, "aic": -1, "inertia": -1, "evar": 1, "recon_err": -1}

_ARROW = {"up": "↑", "down": "↓", "info": ""}

# métrique -> (titre court, sens, explication détaillée affichée par Base.guide())
METRIC_INFO = {
    "silhouette": ("Silhouette", "up",
                   "Compare la distance d'un patient à son cluster et au cluster voisin. 1 = groupes bien séparés, "
                   "0 = chevauchement, < 0 = patients mal rangés."),
    "inertia": ("Inertie (coude)", "down",
                "Dispersion des patients autour du centre de leur cluster. Elle baisse toujours quand on ajoute "
                "des clusters : on cherche le « coude » (là où la baisse ralentit), pas le minimum."),
    "davies_bouldin": ("Davies-Bouldin", "down",
                       "Ressemblance moyenne entre un cluster et son plus proche voisin."),
    "calinski_harabasz": ("Calinski-Harabasz", "up",
                          "Variance entre clusters / variance dans les clusters (favorise souvent beaucoup de clusters)."),
    "bic": ("BIC", "down",
            "Qualité du modèle pénalisée par sa complexité. Un coude est souvent plus raisonnable que le minimum strict."),
    "pct_bruit": ("% en bruit", "down", "Part des patients que l'algorithme refuse de classer."),
    "min_cluster_pct": ("Plus petit cluster (%)", "info",
                        "Un cluster de moins de ~2 % des patients est fragile : à confirmer par la stabilité."),
    "recon_err": ("Erreur de reconstruction (coude)", "down",
                  "Écart relatif entre les données et leur reconstruction par les programmes (NMF). "
                  "Baisse toujours avec le nombre de programmes : chercher le coude."),
    "evar": ("Variance expliquée (R²)", "up",
             "Part de la variabilité des données restituée par les programmes (NMF)."),
}


# =========================================================================== #
# 1. Interface d'un modèle
# =========================================================================== #
class ClusterModel:
    """
    Un modèle = un petit fichier qui décrit :
      name, label        identifiant et nom affiché
      defaults           hyperparamètres par défaut (dict)
      grid               grille explorée par optimize() (dict {hyperparamètre: [valeurs]}).
                         Peut contenir des paramètres de prétraitement (ex. "pca_components": [None, 10]).
      main_hp            hyperparamètre mis en abscisse des graphiques d'optimisation
      criterion          critère de choix : silhouette | silhouette_coverage | calinski_harabasz |
                         davies_bouldin | bic | aic
      soft               True si le modèle donne une confiance d'appartenance
      binary             True si le modèle exige des données 0/1 (Base les prépare alors tout seul)
      nonneg             True si le modèle exige des données >= 0 (Base impose scale=False, pca_components=None)
      plot_metrics       liste de métriques à tracer dans plot_optimization (défaut : silhouette, inertie, ...)
      select(rows, hp)   optionnel : choisit la ligne gagnante à la place du classement par critère
      fit(Z, params, rs) -> (labels, probabilités ou None, extra, métrique de distance)
                         labels : un entier par patient, -1 = bruit
                         extra  : dict libre ; "bic" / "aic" sont repris dans les métriques
    """
    name = "base"
    label = "Modèle"
    defaults: dict = {}
    grid: dict = {}
    main_hp = "n_clusters"
    criterion = "silhouette"
    soft = False
    binary = False
    nonneg = False
    plot_metrics = None

    def fit(self, Z, params, rs):
        raise NotImplementedError

    def select(self, results: pd.DataFrame, main_hp: str):
        """Renvoie l'index de la ligne choisie parmi `results` (lignes valides = colonne "valide"), ou None."""
        return None

    def valid(self, params) -> bool:
        """Écarte les combinaisons incohérentes de la grille (ex. ward + distance non euclidienne)."""
        return True


# nom -> (fichier, classe) ; chargés à la demande pour éviter les imports circulaires
MODELS = {
    "kmeans": ("Model_KMeans", "KMeansModel"),
    "hdbscan": ("Model_HDBSCAN", "HDBSCANModel"),
    "bernoulli": ("Model_Bernoulli", "LCAModel"),
    "nmf": ("Model_NMF", "NMFModel"),
}


def _import_model_module(module: str):
    """Importe le fichier du modèle, que Base soit dans un package (Models/base.py) ou dans un dossier à plat.
    Essaie le nom tel quel puis en minuscules (Windows distingue la casse à l'import)."""
    for name in dict.fromkeys([module, module.lower()]):
        try:
            return importlib.import_module(f".{name}", package=__package__) if __package__ \
                else importlib.import_module(name)
        except ModuleNotFoundError as e:
            if (e.name or "").split(".")[-1].lower() != name.lower():
                raise                                # un autre module manque (sklearn, ...) : on le dit
    raise ImportError(f"Fichier du modèle introuvable : '{module}.py' (cherché à côté de Base). "
                      f"Vérifie le nom dans le dictionnaire MODELS.")


def load_model(model) -> ClusterModel:
    """Accepte un nom ("kmeans"), une classe ou une instance de ClusterModel."""
    if isinstance(model, ClusterModel):
        return model
    if isinstance(model, type) and issubclass(model, ClusterModel):
        return model()
    if isinstance(model, str):
        if model.lower() not in MODELS:
            raise ValueError(f"Modèle inconnu '{model}'. Disponibles : {list(MODELS)}")
        module, cls = MODELS[model.lower()]
        return getattr(_import_model_module(module), cls)()
    raise TypeError("model doit être un nom, une classe ou une instance de ClusterModel")


# =========================================================================== #
# 2. Structures et utilitaires
# =========================================================================== #
@dataclass
class Prepared:
    index: pd.Index
    features: list
    X_raw: pd.DataFrame            # valeurs d'origine (unités de la puce) après gestion des NaN / familles
    B: pd.DataFrame                # positifs (booléens)
    Z: np.ndarray = field(repr=False)   # espace dans lequel on clusterise


@dataclass
class ClusterResult:
    key: str
    model: str
    label: str
    labels: pd.Series              # -1 = bruit ; clusters numérotés du plus gros au plus petit
    probabilities: pd.Series       # confiance d'appartenance (NaN si le modèle est "dur")
    soft: bool
    summary: pd.DataFrame
    profile: pd.DataFrame          # % de patients positifs à chaque molécule, par cluster
    zprofile: pd.DataFrame         # niveau moyen (log, z-score) par cluster
    global_prevalence: pd.Series   # % de positifs sur toute la cohorte
    npos: pd.Series                # nb de molécules positives par patient
    top_features: dict
    metrics: dict
    params: dict
    prep_params: dict
    features: list
    extra: dict = field(repr=False, default_factory=dict)
    Z: np.ndarray = field(repr=False, default=None)
    X2d: np.ndarray = field(repr=False, default=None)
    var2d: tuple = (np.nan, np.nan)
    X3d: np.ndarray = field(repr=False, default=None)
    var3d: tuple = ()


def _cname(i) -> str:
    return "bruit" if i == -1 else f"C{i}"


def _label_order(labels) -> np.ndarray:
    """Anciens labels classés du plus gros cluster au plus petit (bruit exclu)."""
    ks, counts = np.unique(labels[labels != -1], return_counts=True)
    return ks[np.argsort(-counts, kind="stable")]


def _relabel(labels) -> np.ndarray:
    """Renumérote les clusters du plus gros (0) au plus petit ; le bruit reste -1."""
    labels = np.asarray(labels)
    out = np.full_like(labels, -1)
    for new, old in enumerate(_label_order(labels)):
        out[labels == old] = new
    return out


def _palette(clusters):
    k = len(clusters)
    cols = sns.color_palette("tab10", k) if k <= 10 else sns.color_palette("husl", k)
    pal = dict(zip(clusters, cols))
    pal["bruit"] = (0.72, 0.72, 0.72)
    return pal


def _f(x, nd=2):
    return "—" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def _fmt(v):
    """Affichage propre d'un hyperparamètre (None, 5.0 -> 5, ...)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    return str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)


def _read_silhouette(s):
    if s is None or pd.isna(s):
        return "non calculable"
    if s > 0.70:
        return "structure forte"
    if s > 0.50:
        return "structure raisonnable"
    if s > 0.25:
        return "structure faible"
    return "pas de structure nette"


def _metrics(Z, labels, dist_metric, extra) -> dict:
    """Toutes les métriques sont calculées hors bruit, dans l'espace Z."""
    mask = labels != -1
    n = len(labels)
    ks = np.unique(labels[mask])
    k = len(ks)
    nan = np.nan
    m = dict(n_clusters=k, n_bruit=int((~mask).sum()), pct_bruit=round(float(100 * (~mask).mean()), 2),
             min_cluster_pct=nan, silhouette=nan, davies_bouldin=nan, calinski_harabasz=nan, inertia=nan,
             bic=extra.get("bic", nan), aic=extra.get("aic", nan), recon_err=extra.get("recon_err", nan),
             evar=extra.get("evar", nan), distance=dist_metric)
    if k == 0:
        return m
    Zm, lm = Z[mask], labels[mask]
    m["min_cluster_pct"] = round(float(100 * pd.Series(lm).value_counts().min() / n), 2)
    m["inertia"] = float(sum(((Zm[lm == c] - Zm[lm == c].mean(0)) ** 2).sum() for c in ks))
    if k >= 2 and mask.sum() > k:
        try:
            Zs = Zm.astype(bool) if dist_metric == "jaccard" else Zm
            m["silhouette"] = round(float(silhouette_score(Zs, lm, metric=dist_metric)), 4)
        except Exception:
            pass
        m["davies_bouldin"] = round(float(davies_bouldin_score(Zm, lm)), 4)
        m["calinski_harabasz"] = round(float(calinski_harabasz_score(Zm, lm)), 2)
    return m


def _criterion_value(m: dict, crit: str) -> float:
    """Valeur orientée : plus haut = mieux, quel que soit le critère."""
    v = m["silhouette"] * (1 - m["pct_bruit"] / 100) if crit == "silhouette_coverage" else m.get(crit, np.nan)
    return CRITERIA[crit] * v


# =========================================================================== #
# 3. La classe Base
# =========================================================================== #
class Base:
    # colonnes qui ne sont pas des mesures d'IgE : exclues du clustering
    NON_MOLECULES_PREFIX = ("cofacteur",)
    NON_MOLECULES = ("Age_of_onsets", "Skin_Symptoms", "Sensitization", "Gender")

    DPI = 130

    def __init__(self, model="kmeans", key: str | None = None, exclude: list | None = None,
                 columns: list | None = None, families: dict | None = None, out_dir: str = "ANALYSIS",
                 save: bool = True, show: bool = False, **prep):
        """
        model    : "kmeans" | "hdbscan" | "bernoulli", ou une classe / instance de ClusterModel
        key      : puce par défaut (sinon DEFAULT_KEY)
        exclude  : colonnes à retirer (ex. extraits ALEX : Dau_c, Cyn_d...)
        columns  : liste blanche de colonnes (prioritaire sur exclude)
        families : {famille: [molécules]} -> une variable par famille (max des membres)
        out_dir  : dossier de sortie des figures : <out_dir>/<modèle>/<puce>_*.png
        save     : enregistrer les figures (défaut True)
        show     : afficher aussi les figures dans le notebook (défaut False ; aucune fenêtre n'est ouverte)
        **prep   : representation ("log"/"binary"), positivity_threshold, nan_strategy, scale, pca_components
        """
        unknown = set(prep) - set(PREP_DEFAULTS)
        if unknown:
            raise ValueError(f"Options inconnues : {sorted(unknown)}. Prétraitement valide : {sorted(PREP_DEFAULTS)}")
        self.model = load_model(model)
        self.dfs = Vulcain().chip_dict
        self.KEY = key or DEFAULT_KEY
        self.exclude, self.columns, self.families = exclude, columns, families
        self.out_dir, self.save, self.show = Path(out_dir), save, show
        self.prep = {**PREP_DEFAULTS, **prep}

        self.results: dict[str, ClusterResult] = {}
        self.opt_results: dict[str, pd.DataFrame] = {}
        self.opt_meta: dict[str, dict] = {}
        self.best_params: dict[str, dict] = {}
        self.summary_table: pd.DataFrame | None = None
        self._cache: dict = {}

    # ------------------------------------------------------------------ #
    # Données
    # ------------------------------------------------------------------ #
    def get_data(self, key: str | None = None) -> pd.DataFrame:
        """DataFrame numérique des seules molécules de la puce (colonnes non-IgE et `exclude` retirées)."""
        df = self.dfs[key or self.KEY]
        if self.columns is not None:
            return df[list(self.columns)].apply(pd.to_numeric, errors="coerce")
        excl = set(self.exclude or [])
        cols = [c for c in df.columns if c not in self.NON_MOLECULES and c not in excl
                and not str(c).startswith(self.NON_MOLECULES_PREFIX)]
        return df[cols].apply(pd.to_numeric, errors="coerce")        # texte -> NaN

    def _split(self, params: dict):
        """Sépare les paramètres du modèle et ceux du prétraitement, avec les valeurs par défaut."""
        unknown = set(params) - set(self.model.defaults) - set(PREP_DEFAULTS)
        if unknown:
            raise ValueError(f"Paramètres inconnus pour '{self.model.name}' : {sorted(unknown)}\n"
                             f"  du modèle : {sorted(self.model.defaults)}\n"
                             f"  de prétraitement : {sorted(PREP_DEFAULTS)}")
        p = {**self.model.defaults, **{k: v for k, v in params.items() if k in self.model.defaults}}
        prep = {**self.prep, **{k: v for k, v in params.items() if k in PREP_DEFAULTS}}
        if self.model.binary:                                   # le modèle impose des données 0/1
            prep.update(representation="binary", scale=False, pca_components=None)
        elif self.model.nonneg:                                 # le modèle impose des données >= 0
            prep.update(scale=False, pca_components=None)
        return p, prep

    def _prepared(self, key: str, prep_kw: dict) -> Prepared:
        ck = (key, tuple(sorted((k, str(v)) for k, v in prep_kw.items())))
        if ck not in self._cache:
            self._cache[ck] = self._prepare(self.get_data(key), self.families, **prep_kw)
        return self._cache[ck]

    @staticmethod
    def _prepare(df, families, representation, positivity_threshold, nan_strategy, scale, pca_components):
        """
        representation : "log"    -> log10(1 + valeur)                    (niveaux d'IgE)
                         "binary" -> 1 si valeur > positivity_threshold   (profils de sensibilisation)
        """
        X = df.copy()
        if nan_strategy == "zero":
            X = X.fillna(0)
        elif nan_strategy == "median":
            X = X.fillna(X.median())
        elif nan_strategy == "drop":
            X = X.dropna()
        else:
            raise ValueError("nan_strategy ∈ {'zero','median','drop'}")
        X = X.loc[:, X.std() > 0]

        if families:
            agg = {f: X[[m for m in mols if m in X.columns]].max(axis=1)
                   for f, mols in families.items() if any(m in X.columns for m in mols)}
            if not agg:
                raise ValueError("Aucune molécule des familles n'est présente dans les données.")
            X = pd.DataFrame(agg, index=X.index)

        B = X > positivity_threshold
        if representation == "binary":
            M = B.astype(float)
        elif representation == "log":
            M = np.log10(1 + X.clip(lower=0))
        else:
            raise ValueError("representation ∈ {'log','binary'}")
        keep = M.std() > 0
        X, B, M = X.loc[:, keep], B.loc[:, keep], M.loc[:, keep]

        Z = StandardScaler().fit_transform(M) if scale else M.to_numpy(float)
        if pca_components is not None:                # int = nb de composantes ; float = variance expliquée
            Z = PCA(n_components=pca_components, random_state=0).fit_transform(Z)
        return Prepared(index=X.index, features=list(X.columns), X_raw=X, B=B, Z=Z)

    # ------------------------------------------------------------------ #
    # Un essai
    # ------------------------------------------------------------------ #
    def fit(self, key: str | None = None, plot: bool = True, store: bool = True, n_top_features: int = 5,
            random_state: int = 0, **params) -> ClusterResult:
        """Entraîne le modèle avec les hyperparamètres donnés (les autres = valeurs par défaut)."""
        key = key or self.KEY
        p, prep_kw = self._split(params)
        res = self._build_result(key, self._prepared(key, prep_kw), p, prep_kw, random_state, n_top_features)
        if store:
            self.results[key] = res
        if plot:
            self._plot_result(key, res)
        return res

    def _build_result(self, key, prep, p, prep_kw, rs, n_top) -> ClusterResult:
        labels, proba, extra, dm = self.model.fit(prep.Z, p, rs)
        order, labels = _label_order(np.asarray(labels)), _relabel(labels)
        metrics = _metrics(prep.Z, labels, dm, extra)
        if "H" in extra:                      # modèle à composantes (NMF) : lignes rangées comme les clusters C0, C1...
            k = extra["H"].shape[0]
            full = list(order) + [i for i in range(k) if i not in order]
            cols = [f"C{j}" for j in range(k)]
            extra["H"] = pd.DataFrame(extra["H"][full], index=cols, columns=prep.features)
            extra["share"] = pd.DataFrame(extra["share"][:, full], index=prep.index, columns=cols)
        Z = prep.Z
        if Z.shape[1] > 2:
            pca = PCA(n_components=2, random_state=rs).fit(Z)
            X2d, var2d = pca.transform(Z), tuple(100 * pca.explained_variance_ratio_)
        else:
            X2d, var2d = Z[:, :2], (np.nan, np.nan)
        X3d, var3d = None, ()
        if Z.shape[1] >= 3:
            pca3 = PCA(n_components=3, random_state=rs).fit(Z)
            X3d, var3d = pca3.transform(Z), tuple(100 * pca3.explained_variance_ratio_)
        res = ClusterResult(
            key=key, model=self.model.name, label=self.model.label,
            labels=pd.Series(labels, index=prep.index, name="cluster"),
            probabilities=pd.Series(proba if proba is not None else np.nan, index=prep.index, name="proba"),
            soft=self.model.soft, summary=None, profile=None, zprofile=None, global_prevalence=None,
            npos=prep.B.sum(axis=1), top_features=None, metrics=metrics, params=p, prep_params=prep_kw,
            features=prep.features, extra=extra, Z=Z, X2d=X2d, var2d=var2d, X3d=X3d, var3d=var3d)
        self._summarize(res, prep, n_top)
        return res

    @staticmethod
    def _summarize(res: ClusterResult, prep: Prepared, n_top: int):
        labels = res.labels.to_numpy()
        names = np.array([_cname(l) for l in labels])
        order = [_cname(l) for l in sorted(set(labels), key=lambda l: (l == -1, l))]

        glob = prep.B.mean() * 100
        prev = prep.B.groupby(names).mean().mul(100).loc[order]
        X_log = np.log10(1 + prep.X_raw.clip(lower=0))
        zprof = ((X_log - X_log.mean()) / X_log.std()).groupby(names).mean().loc[order]

        top = {}
        for c in order:
            if c == "bruit":
                continue
            diff = (prev.loc[c] - glob).sort_values(ascending=False)
            diff = diff[diff >= 10].head(n_top)
            top[c] = pd.DataFrame({"% dans le cluster": prev.loc[c, diff.index],
                                   "% cohorte": glob[diff.index], "écart (pts)": diff}).round(1)

        g = pd.DataFrame({"c": names, "proba": res.probabilities.to_numpy(), "npos": res.npos.to_numpy()})
        summary = g.groupby("c").agg(taille=("npos", "size"), proba_moy=("proba", "mean"),
                                     npos_median=("npos", "median")).loc[order]
        summary.insert(1, "pct", 100 * summary["taille"] / len(g))
        summary["molécules sur-représentées"] = [
            ", ".join(top[c].index[:3]) if c in top and len(top[c]) else "—" for c in summary.index]
        if not res.soft:
            summary = summary.drop(columns="proba_moy")
        summary = summary.round(2)
        summary.index.name = "cluster"

        res.summary, res.profile, res.zprofile = summary, prev, zprof
        res.global_prevalence, res.top_features = glob, top

    def print_summary(self, key: str | None = None):
        res = self.results[key or self.KEY]
        mt = res.metrics
        print(f"[{res.key}] {res.label}")
        print("  paramètres   :", {k: v for k, v in res.params.items() if v is not None})
        print("  prétraitement:", res.prep_params)
        print(f"  clusters={mt['n_clusters']} | bruit={mt['pct_bruit']}% | silhouette={mt['silhouette']} "
              f"({_read_silhouette(mt['silhouette'])}) | inertie={mt['inertia']:.1f} | "
              f"Davies-Bouldin={mt['davies_bouldin']} | Calinski-Harabasz={mt['calinski_harabasz']}"
              + (f" | BIC={mt['bic']:.0f}" if not pd.isna(mt["bic"]) else "")
              + (f" | variance expliquée={100 * mt['evar']:.0f}%" if not pd.isna(mt["evar"]) else ""))
        print()
        print(res.summary.to_string(), "\n")
        for c, t in res.top_features.items():
            print(f"{c} — molécules sur-représentées par rapport à la cohorte :")
            print(t.to_string() if len(t) else "   (aucune : cluster peu sensibilisé)", "\n")

    # ------------------------------------------------------------------ #
    # Optimisation
    # ------------------------------------------------------------------ #
    def optimize(
        self,
        key: str | None = None,
        param_grid: dict | None = None,      # remplace la grille du modèle ; peut inclure du prétraitement
        n_iter: int | None = None,           # None = grille complète ; sinon n combinaisons tirées au hasard
        criterion: str | None = None,        # défaut : celui du modèle
        max_noise: float = 1.0,
        min_clusters: int = 2,
        max_clusters: int = 15,
        min_cluster_pct: float = 0.0,        # ex. 2.0 : rejette les solutions avec un cluster < 2 % des patients
        fixed: dict | None = None,           # paramètres fixés (ex. {"representation": "binary"})
        stability_top: int = 0,              # stabilité (ARI) des N meilleures lignes
        stability_rep: int = 5,
        random_state: int = 0,
        verbose: bool = True,
        plot: bool = True,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Teste une grille et affiche, pour chaque combinaison : nb de clusters, % de bruit, silhouette, inertie,
        Davies-Bouldin, Calinski-Harabasz, BIC/AIC (si le modèle en a), taille du plus petit cluster.
        Résultats : self.opt_results[key] (tableau trié) et self.best_params[key].
        """
        key, mdl = key or self.KEY, self.model
        criterion = criterion or mdl.criterion
        if criterion not in CRITERIA:
            raise ValueError(f"criterion ∈ {list(CRITERIA)}")
        if criterion == "inertia":
            print("Attention : l'inertie baisse mécaniquement avec k, elle choisira toujours le plus grand k.")
        grid, fixed = param_grid or mdl.grid, fixed or {}
        keys = list(grid)

        combos = [dict(zip(keys, c)) for c in itertools.product(*grid.values())]
        combos = [c for c in combos if mdl.valid({**mdl.defaults, **fixed, **c})]
        if n_iter is not None and n_iter < len(combos):
            rng = np.random.default_rng(random_state)
            combos = [combos[i] for i in rng.choice(len(combos), n_iter, replace=False)]
        if verbose:
            print(f"[{key}] {mdl.label} : {len(combos)} combinaisons, critère = {criterion}")

        rows = []
        for i, c in enumerate(combos, 1):
            full = {**fixed, **c}
            try:
                p, prep_kw = self._split(full)
                prep = self._prepared(key, prep_kw)
                labels, _, extra, dm = mdl.fit(prep.Z, p, random_state)
                m = _metrics(prep.Z, _relabel(labels), dm, extra)
                crit = _criterion_value(m, criterion)
                ok = (min_clusters <= m["n_clusters"] <= max_clusters
                      and m["pct_bruit"] / 100 <= max_noise
                      and (pd.isna(m["min_cluster_pct"]) or m["min_cluster_pct"] >= min_cluster_pct)
                      and not np.isnan(crit))
                rows.append({**c, "k": m["n_clusters"],
                             **{k: m[k] for k in ("pct_bruit", "min_cluster_pct", "silhouette", "inertia",
                                                  "davies_bouldin", "calinski_harabasz", "bic", "aic",
                                                  "recon_err", "evar")},
                             "critere": CRITERIA[criterion] * crit if not np.isnan(crit) else np.nan,
                             "score": crit if ok else np.nan, "valide": ok, "_params": full})
            except Exception as e:
                rows.append({**c, "valide": False, "score": np.nan, "erreur": str(e)[:70], "_params": full})
            if verbose and i % 10 == 0:
                print(f"  {i}/{len(combos)}")

        results = (pd.DataFrame(rows).sort_values("score", ascending=False, na_position="last")
                   .reset_index(drop=True))
        self.opt_results[key] = results                       # sauvegardé AVANT toute erreur, pour inspection
        varied = [k for k in keys if len(set(map(str, grid[k]))) > 1]
        main = mdl.main_hp if mdl.main_hp in varied else (varied[0] if varied else keys[0])
        self.opt_meta[key] = dict(criterion=criterion, main_hp=main, grid_keys=keys)

        shown = keys + [c for c in ("k", "pct_bruit", "min_cluster_pct", "silhouette", "inertia", "davies_bouldin",
                                    "calinski_harabasz", "bic", "aic", "recon_err", "evar")
                        if c in results and (c in ("k", "silhouette") or results[c].notna().any())]
        if not results["valide"].any():
            print(f"[{key}] Aucune combinaison ne respecte les contraintes. Essais les moins bruités :")
            print(results.sort_values("pct_bruit").head(5)[shown].to_string())
            if "erreur" in results:
                print("Erreurs :", results["erreur"].dropna().unique()[:3])
            raise RuntimeError(f"Aucune combinaison valide (max_noise={max_noise}, clusters {min_clusters}-"
                               f"{max_clusters}, min_cluster_pct={min_cluster_pct}). Voir b.opt_results['{key}'].")

        pick = mdl.select(results, main)                      # certains modèles imposent leur propre règle de choix
        if pick is not None:
            results = pd.concat([results.loc[[pick]], results.drop(index=pick)]).reset_index(drop=True)
            self.opt_results[key] = results

        if stability_top > 0:
            results["stab_ari"] = np.nan
            for i in results.index[results["valide"]][:stability_top]:
                p, prep_kw = self._split(results.at[i, "_params"])
                results.at[i, "stab_ari"] = self._stability(self._prepared(key, prep_kw).Z, p, stability_rep,
                                                            rs=random_state)[0]
            shown.append("stab_ari")

        best = dict(results.iloc[0]["_params"])
        self.best_params[key] = best
        self.opt_meta[key]["best_x"] = float(pd.to_numeric(results.iloc[0][main], errors="coerce"))
        if verbose:
            print(f"\nMeilleurs essais (critère {criterion}) :")
            print(results[results["valide"]].head(10)[shown].round(3).to_string())
            print("\nMeilleurs hyperparamètres :", best)
        if plot:
            self.plot_optimization(key)
        return results, best

    def _stability(self, Z, params, n_rep=10, frac=0.8, rs=0):
        """ARI moyen entre deux clusterings indépendants sur deux sous-échantillons (comparés sur leur
        intersection). 1 = mêmes groupes à chaque tirage ; proche de 0 = groupes qui changent à chaque tirage."""
        rng = np.random.default_rng(rs)
        n, size, aris = len(Z), int(frac * len(Z)), []
        for r in range(n_rep):
            L = []
            for _ in range(2):
                idx = rng.choice(n, size, replace=False)
                lab = np.full(n, -2)
                lab[idx] = _relabel(self.model.fit(Z[idx], params, rs + r)[0])
                L.append(lab)
            mask = (L[0] >= 0) & (L[1] >= 0)
            if mask.sum() > 10 and len(set(L[0][mask])) > 1 and len(set(L[1][mask])) > 1:
                aris.append(adjusted_rand_score(L[0][mask], L[1][mask]))
        return (float(np.mean(aris)), float(np.std(aris))) if aris else (np.nan, np.nan)

    def stability(self, key: str | None = None, n_rep: int = 10, frac: float = 0.8, random_state: int = 0):
        """Stabilité du résultat stocké. > 0,8 : très stable | 0,6-0,8 : correct | < 0,5 : instable."""
        key = key or self.KEY
        res = self.results[key]
        m, s = self._stability(res.Z, res.params, n_rep, frac, random_state)
        res.metrics["stability_ari"], res.metrics["stability_std"] = m, s
        print(f"[{key}] {res.label} : stabilité ARI = {m:.2f} ± {s:.2f}")
        return m, s

    # ------------------------------------------------------------------ #
    # Graphiques : objets Figure (sans pyplot, sans fenêtre), enregistrés dans <out_dir>/<modèle>/.
    # Marges fixes (pas de layout automatique), titres courts, explication en bas de figure :
    # rendu identique sous matplotlib 3.10 / 3.11, quelle que soit la police.
    # ------------------------------------------------------------------ #
    def _folder(self) -> Path:
        """<out_dir>/<modèle>/ (créé si besoin)."""
        mname = getattr(getattr(self, "model", None), "name", None) or getattr(self, "name", "modele")
        folder = self.out_dir / mname
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _finish(self, fig: Figure, key: str, name: str, save=None, show=None) -> Path | None:
        """Enregistre la figure dans <out_dir>/<modèle>/<puce>_<name>.png et/ou l'affiche dans le notebook."""
        save, show = self.save if save is None else save, self.show if show is None else show
        path = None
        if save:
            path = self._folder() / f"{key}_{name}.png"
            fig.savefig(path, dpi=self.DPI)
            print(f"  figure enregistrée : {path}")
        if show:
            try:
                from IPython.display import Image, display
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=110)
                display(Image(data=buf.getvalue()))
            except ImportError:
                pass
        return path

    @staticmethod
    def _best_per_x(d, xhp):
        """Pour chaque valeur de l'hyperparamètre principal, la ligne gagnante (selon le critère de choix)."""
        ok = d[d["valide"]].copy()
        ok["_x"] = pd.to_numeric(ok[xhp], errors="coerce")
        return ok.dropna(subset=["_x"]).sort_values("score").groupby("_x").tail(1).sort_values("_x")

    @staticmethod
    def _card(ax, rows):
        """Fiche de scores : (libellé, valeur) alignés ; (None, texte) = remarque grise ; None = espace."""
        ax.axis("off")
        y = 1.0
        for r in rows:
            if r is None:
                y -= .04
            elif r[0] is None:
                ax.text(0, y + .01, r[1], va="top", fontsize=8.5, color="gray", style="italic")
                y -= .07
            else:
                ax.text(0, y, r[0], va="top", fontsize=10, color="#333")
                ax.text(1, y, r[1], va="top", ha="right", fontsize=10, fontweight="bold")
                y -= .085

    def plot_optimization(self, key: str | None = None, save: bool | None = None,
                          show: bool | None = None) -> list[Path]:
        """
        Une figure par métrique (silhouette, inertie, ...) + une figure « 5 meilleurs essais », enregistrées dans
        <out_dir>/<modèle>/<puce>_opt_*.png. Chaque figure porte son explication en bas (détails : Base.guide()).
        """
        key = key or self.KEY
        d, meta = self.opt_results[key].copy(), self.opt_meta[key]
        xhp, best_x = meta["main_hp"], meta.get("best_x", np.nan)
        d["_x"] = pd.to_numeric(d[xhp], errors="coerce")
        mets = self.model.plot_metrics or ["silhouette", "inertia", "davies_bouldin", "calinski_harabasz",
                                           "bic" if d["bic"].notna().any() else
                                           ("pct_bruit" if d["pct_bruit"].fillna(0).max() > 0 else "min_cluster_pct")]
        head = f"{key} — optimisation {self.model.label}   (hyperparamètre : {xhp} · critère : {meta['criterion']})"
        bp_all, paths = self._best_per_x(d, xhp), []

        # 1) une figure par métrique ---------------------------------------
        for i, m in enumerate(mets, 1):
            title, sense, helptext = METRIC_INFO[m]
            fig = Figure(figsize=(11, 6))
            fig.subplots_adjust(left=.09, right=.97, top=.83, bottom=.22)
            ax = fig.add_subplot(111)
            s = d[d[m].notna() & d["_x"].notna()]
            if len(s):
                bad, ok = s[~s["valide"]], s[s["valide"]]
                if len(bad):
                    ax.scatter(bad["_x"], bad[m], facecolors="none", edgecolors="gray", s=45, alpha=.65,
                               label="hors contraintes")
                if len(ok):
                    ax.scatter(ok["_x"], ok[m], color="#2b7bba", s=55, alpha=.75, label="valide")
                bp = bp_all[bp_all[m].notna()]
                if sense != "info" and len(bp):
                    ax.plot(bp["_x"], bp[m], color="k", lw=1.8, marker="o", ms=5, label="meilleur par valeur")
                if not np.isnan(best_x):
                    ax.axvline(best_x, color="crimson", ls="--", lw=1.5, label="choix retenu")
                if (s["_x"] % 1 == 0).all():
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.legend(fontsize=9, loc="best", frameon=True)
            ax.grid(True, linestyle=":", alpha=.5)
            ax.set_xlabel(xhp)
            ax.set_ylabel(title)
            ax.set_title(f"{title} {_ARROW[sense]}".strip(), loc="left", fontweight="bold", fontsize=13)
            fig.suptitle(head, fontsize=10.5, color="dimgray", y=.975)
            fig.text(.09, .03, textwrap.fill(helptext + "  Points = un par combinaison testée ; trait noir = meilleure "
                     f"combinaison pour chaque valeur de {xhp} ; tirets rouges = choix retenu.", 125),
                     fontsize=9, color="dimgray", va="bottom")
            paths.append(self._finish(fig, key, f"opt_{i}_{m}", save, show))

        # 2) récapitulatif : 5 meilleurs essais ----------------------------
        fig = Figure(figsize=(11, 6))
        fig.subplots_adjust(left=.05, right=.97, top=.83, bottom=.12)
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.set_title("5 meilleurs essais", loc="left", fontweight="bold", fontsize=13)
        lines = []
        for r, (_, row) in enumerate(d[d["valide"]].head(5).iterrows(), 1):
            hp = ", ".join(f"{k}={_fmt(row[k])}" for k in meta["grid_keys"])
            stab = f" | stab={row['stab_ari']:.2f}" if "stab_ari" in row and not pd.isna(row["stab_ari"]) else ""
            lines += [textwrap.fill(f"{r}. {hp}", 90, subsequent_indent="    "),
                      f"    -> k={int(row['k'])} | sil={_f(row['silhouette'])} | bruit={row['pct_bruit']:.0f}% "
                      f"| min={_f(row['min_cluster_pct'], 1)}%{stab}", ""]
        ax.text(0, .98, "\n".join(lines), va="top", ha="left", fontsize=10.5, family="monospace")
        fig.suptitle(head, fontsize=10.5, color="dimgray", y=.975)
        fig.text(.05, .03, "Classés selon le critère de choix. Regarde aussi la taille du plus petit cluster (min) "
                 "et la stabilité (stab : 1 = clusters reproductibles).", fontsize=9, color="dimgray", va="bottom")
        paths.append(self._finish(fig, key, "opt_top5", save, show))
        return paths

    def plot_overview(self, key: str | None = None, res: ClusterResult | None = None, profile: str = "prevalence",
                      max_features: int = 30, figsize=(16, 9.5), save: bool | None = None,
                      show: bool | None = None) -> Path | None:
        """
        Synthèse en UNE page : carte 2D, tailles, scores, profil (heatmap), nb de positifs par patient.
        Enregistrée dans <out_dir>/<modèle>/<puce>_clusters_0_synthese.png.
        """
        res = res or self.results[key or self.KEY]
        names = np.array([_cname(l) for l in res.labels])
        clusters = sorted(set(names) - {"bruit"}, key=lambda s: int(s[1:]))
        has_noise = (names == "bruit").any()
        pal, mt = _palette(clusters), res.metrics

        fig = Figure(figsize=figsize)
        gs = fig.add_gridspec(2, 3, left=.055, right=.985, top=.90, bottom=.21, wspace=.30, hspace=.60,
                              width_ratios=[1.35, 1, .9])
        T = dict(loc="left", fontweight="bold", fontsize=11)

        # 1) carte 2D -------------------------------------------------------
        ax = fig.add_subplot(gs[0, 0])
        if has_noise:
            m = names == "bruit"
            ax.scatter(res.X2d[m, 0], res.X2d[m, 1], c=[pal["bruit"]], s=12, alpha=.45, label="bruit")
        for c in clusters:
            m = names == c
            s = 16 + 36 * res.probabilities[m].to_numpy() if res.soft else 22
            ax.scatter(res.X2d[m, 0], res.X2d[m, 1], c=[pal[c]], s=s, alpha=.8, edgecolor="white",
                       linewidth=.3, label=c)
        v = res.var2d
        ax.set(xlabel="Axe 1" + ("" if pd.isna(v[0]) else f" ({v[0]:.0f} % de la variabilité)"),
               ylabel="Axe 2" + ("" if pd.isna(v[1]) else f" ({v[1]:.0f} %)"))
        ax.set_title("Carte des patients (PCA)", **T)
        ax.legend(fontsize=8, ncol=2 if len(clusters) > 5 else 1, frameon=True)

        # 2) tailles --------------------------------------------------------
        ax = fig.add_subplot(gs[0, 1])
        sm = res.summary
        sns.barplot(x=sm.index, y=sm["taille"], hue=sm.index, palette=pal, legend=False, ax=ax)
        for i, (t, p) in enumerate(zip(sm["taille"], sm["pct"])):
            ax.text(i, t, f"{p:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.set(xlabel="", ylabel="Patients")
        ax.set_title("Taille des clusters", **T)

        # 3) scores ---------------------------------------------------------
        ax = fig.add_subplot(gs[0, 2])
        rows = [("Modèle", res.label), ("Clusters", str(mt["n_clusters"])), ("Bruit", f"{mt['pct_bruit']} %"),
                ("Plus petit cluster", f"{_f(mt['min_cluster_pct'], 1)} %"), None,
                ("Silhouette", _f(mt["silhouette"])), (None, _read_silhouette(mt["silhouette"])),
                ("Davies-Bouldin", _f(mt["davies_bouldin"])), ("Calinski-Harabasz", _f(mt["calinski_harabasz"], 0))]
        if not pd.isna(mt["evar"]):
            rows += [("Variance expliquée", f"{100 * mt['evar']:.0f} %"), ("Erreur reconstruction", _f(mt["recon_err"]))]
        else:
            rows += [("Inertie", _f(mt["inertia"], 0))]
        if not pd.isna(mt["bic"]):
            rows += [("BIC", _f(mt["bic"], 0))]
        if "stability_ari" in mt:
            rows += [("Stabilité (ARI)", _f(mt["stability_ari"]))]
        self._card(ax, rows)
        ax.set_title("Scores", **T)

        # 4) profil des clusters -------------------------------------------
        ax = fig.add_subplot(gs[1, :2])
        if clusters:
            if profile == "prevalence":
                P = res.profile.copy()
                P.loc["cohorte"] = res.global_prevalence
                kw = dict(cmap="YlOrRd", vmin=0, vmax=100, cbar_kws={"label": "% positifs", "shrink": .85})
                what = "% de patients positifs"
            else:
                P = res.zprofile.copy()
                kw = dict(cmap="vlag", center=0, cbar_kws={"label": "z-score (log)", "shrink": .85})
                what = "niveau moyen d'IgE (z-score)"
            body = res.profile.drop(index="bruit", errors="ignore")
            keep = body.var().sort_values(ascending=False).head(max_features).index
            peak = body[keep].idxmax()                           # cluster où chaque molécule est la plus fréquente
            rank = {c: i for i, c in enumerate(body.index)}
            keep = sorted(keep, key=lambda f: (rank[peak[f]], -body.at[peak[f], f]))        # blocs en diagonale
            sns.heatmap(P[keep], annot=(len(keep) <= 15 and len(P) <= 10), fmt=".0f", ax=ax, **kw)
            if profile == "prevalence":
                ax.axhline(len(P) - 1, color="white", lw=5)      # sépare la ligne « cohorte »
            ax.set(xlabel="", ylabel="")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor", fontsize=8)
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
            ax.set_title(f"Profil des clusters : {what} ({len(keep)} molécules les plus discriminantes)", **T)
        else:
            ax.axis("off")
            ax.text(.5, .5, "Aucun cluster trouvé (tout est classé en bruit)", ha="center", fontsize=12)

        # 5) nb de molécules positives par patient --------------------------
        ax = fig.add_subplot(gs[1, 2])
        d = pd.DataFrame({"cluster": names, "npos": res.npos.to_numpy()})
        sns.boxplot(data=d, x="cluster", y="npos", order=clusters + (["bruit"] if has_noise else []), hue="cluster",
                    palette=pal, legend=False, showfliers=False, ax=ax)
        ax.set(xlabel="", ylabel="Molécules positives")
        ax.set_title("Positifs par patient", **T)

        fig.suptitle(f"{res.key} — {res.label} : {mt['n_clusters']} clusters"
                     + (f", {mt['pct_bruit']} % de bruit" if has_noise else ""), fontsize=14, fontweight="bold", y=.97)
        fig.text(.055, .02,
                 "Carte : 1 point = 1 patient, des points proches ont des profils proches (axes = directions de plus forte variabilité)."
                 "  ·  Silhouette : 1 = groupes bien séparés, 0 = chevauchement.\n"
                 "Profil : 80 = 80 % des patients du cluster sont positifs à la molécule ; la ligne « cohorte » sert de référence."
                 "  ·  Boîtes : nombre de molécules positives par patient (≈ 0 = non sensibilisés).",
                 fontsize=9, color="dimgray", va="bottom")
        return self._finish(fig, res.key, "clusters_0_synthese", save, show)

    def plot_clusters(self, key: str | None = None, res: ClusterResult | None = None, profile: str = "prevalence",
                      max_features: int = 30, figsize=(20, 10), save: bool | None = None,
                      show: bool | None = None, overview: bool = True) -> list[Path]:
        """
        Une figure enregistrée par graphique, dans <out_dir>/<modèle>/ :
          0_synthese (page de synthèse) · 1_carte (2D) · 1b_carte3d (HTML interactif, si plotly) · 2_tailles ·
          3_scores · 4_profil (heatmap) · 5_polysensibilisation · 6_similarite · 7_confiance · 8_silhouette
        profile : "prevalence" (% de patients positifs, plus lisible) ou "zscore" (niveau moyen d'IgE).
        figsize : taille de référence des figures individuelles.
        """
        res = res or self.results[key or self.KEY]
        Zs = getattr(res, "Z", None)
        if Zs is None:                                          # anciennes versions de ClusterResult
            Zs = res.X
        names = np.array([_cname(l) for l in res.labels])
        clusters = sorted(set(names) - {"bruit"}, key=lambda s: int(s[1:]))
        has_noise = (names == "bruit").any()
        pal, mt = _palette(clusters), res.metrics
        order = clusters + (["bruit"] if has_noise else [])
        W, H = figsize
        header = (f"{res.key} — {res.label} : {mt['n_clusters']} clusters"
                  + (f", {mt['pct_bruit']} % de bruit" if has_noise else ""))
        paths = []
        if overview:
            paths.append(self.plot_overview(res=res, profile=profile, max_features=max_features,
                                            save=save, show=show))

        def new_fig(w=None, h=None, **margins):
            """Figure à marges fixes + son unique axe."""
            m = dict(left=.09, right=.97, top=.84, bottom=.21)
            m.update(margins)
            f = Figure(figsize=(w or W * .55, h or H * .6))
            f.subplots_adjust(**m)
            return f, f.add_subplot(111), m["left"]

        def done(f, ax, left, name, title, caption, wrap=125):
            """Titre, en-tête, explication en bas, puis enregistrement."""
            ax.set_title(title, loc="left", fontweight="bold", fontsize=13)
            f.suptitle(header, fontsize=10.5, color="dimgray", y=.975)
            f.text(left, .03, textwrap.fill(caption, wrap), fontsize=9, color="dimgray", va="bottom")
            paths.append(self._finish(f, res.key, f"clusters_{name}", save, show))

        # 1) carte 2D -------------------------------------------------------
        fig, ax, L = new_fig()
        if has_noise:
            m = names == "bruit"
            ax.scatter(res.X2d[m, 0], res.X2d[m, 1], c=[pal["bruit"]], s=12, alpha=.45, label=f"bruit (n={m.sum()})")
        for c in clusters:
            m = names == c
            s = 16 + 36 * res.probabilities[m].to_numpy() if res.soft else 22
            ax.scatter(res.X2d[m, 0], res.X2d[m, 1], c=[pal[c]], s=s, alpha=.8, edgecolor="white", linewidth=.3,
                       label=f"{c} (n={m.sum()})")
        v = res.var2d
        ax.set(xlabel="Axe 1" + ("" if pd.isna(v[0]) else f" ({v[0]:.0f} % de la variabilité)"),
               ylabel="Axe 2" + ("" if pd.isna(v[1]) else f" ({v[1]:.0f} % de la variabilité)"))
        ax.legend(frameon=True, fontsize=8, loc="best", ncol=2 if len(clusters) > 6 else 1)
        done(fig, ax, L, "1_carte", "Carte des patients (projection PCA)",
             "Un point = un patient ; deux points proches ont des profils proches. Les axes sont les 2 directions où "
             "les patients varient le plus (le % indique la part de variabilité conservée : s'il est faible, l'image "
             "déforme beaucoup la réalité)." + (" Taille du point = confiance d'appartenance." if res.soft else ""))

        # 1b) carte 3D interactive (plotly) -> HTML ---------------------------
        X3 = getattr(res, "X3d", None)
        var3 = getattr(res, "var3d", ())
        if X3 is None and Zs.shape[1] >= 3:
            pca3 = PCA(n_components=3, random_state=0).fit(Zs)
            X3, var3 = pca3.transform(Zs), tuple(100 * pca3.explained_variance_ratio_)
        if X3 is not None:
            try:
                import plotly.graph_objects as go
                prob = res.probabilities.to_numpy() if res.soft else np.ones(len(names))
                npos = res.npos.to_numpy()
                pf = go.Figure()
                for c in order:
                    m = names == c
                    pf.add_trace(go.Scatter3d(
                        x=X3[m, 0], y=X3[m, 1], z=X3[m, 2], mode="markers", name=f"{c} (n={m.sum()})",
                        marker=dict(size=4 + 6 * prob[m], opacity=.45 if c == "bruit" else .85,
                                    color=f"rgb{tuple(int(255 * x) for x in pal[c])}", line=dict(width=.5, color="white")),
                        customdata=np.stack([prob[m], npos[m]], axis=-1),
                        hovertemplate=("<b>" + c + "</b><br>confiance : %{customdata[0]:.2f}<br>"
                                       "molécules positives : %{customdata[1]}<br>"
                                       "Axe 1 : %{x:.2f} | Axe 2 : %{y:.2f} | Axe 3 : %{z:.2f}<extra></extra>")))
                ax_t = [f"Axe {i + 1}" + (f" ({var3[i]:.0f} %)" if i < len(var3) else "") for i in range(3)]
                pf.update_layout(title=f"{header} — carte 3D (PCA)", width=950, height=750,
                                 scene=dict(xaxis_title=ax_t[0], yaxis_title=ax_t[1], zaxis_title=ax_t[2]),
                                 legend=dict(itemsizing="constant"), margin=dict(l=0, r=0, t=60, b=0))
                if self.save if save is None else save:
                    html = self._folder() / f"{res.key}_clusters_1b_carte3d.html"
                    pf.write_html(str(html), include_plotlyjs="directory")   # plotly.min.js partagé dans le dossier
                    print(f"  figure enregistrée : {html}")
                    paths.append(html)
                if self.show if show is None else show:
                    pf.show()
            except ImportError:
                print("  (plotly absent : carte 3D interactive omise ; pip install plotly)")

        # 2) tailles --------------------------------------------------------
        fig, ax, L = new_fig()
        sm = res.summary
        sns.barplot(x=sm.index, y=sm["taille"], hue=sm.index, palette=pal, legend=False, ax=ax)
        for i, (t, p) in enumerate(zip(sm["taille"], sm["pct"])):
            ax.text(i, t, f"{p:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.set(xlabel="", ylabel="Patients")
        done(fig, ax, L, "2_tailles", "Taille des clusters",
             "Nombre de patients par groupe." + (" « bruit » = patients que l'algorithme ne classe pas."
                                                 if has_noise else " Ici chaque patient est classé."))

        # 3) scores ---------------------------------------------------------
        fig, ax, L = new_fig(6.8, 6.2, left=.08, right=.92, top=.86, bottom=.14)
        rows = [("Modèle", res.label), ("Clusters", str(mt["n_clusters"])), ("Bruit", f"{mt['pct_bruit']} %"),
                ("Plus petit cluster", f"{_f(mt['min_cluster_pct'], 1)} %"), None,
                ("Silhouette", _f(mt["silhouette"])), (None, _read_silhouette(mt["silhouette"])),
                ("Davies-Bouldin", _f(mt["davies_bouldin"])), ("Calinski-Harabasz", _f(mt["calinski_harabasz"], 0))]
        if not pd.isna(mt["evar"]):
            rows += [("Variance expliquée", f"{100 * mt['evar']:.0f} %"), ("Erreur reconstruction", _f(mt["recon_err"]))]
        else:
            rows += [("Inertie", _f(mt["inertia"], 0))]
        if not pd.isna(mt["bic"]):
            rows += [("BIC", _f(mt["bic"], 0)), ("AIC", _f(mt["aic"], 0))]
        if "stability_ari" in mt:
            rows += [("Stabilité (ARI)", _f(mt["stability_ari"]))]
        self._card(ax, rows)
        done(fig, ax, L, "3_scores", "Qualité du découpage",
             "Les scores comparent les groupes entre eux ; ils ne disent pas si les groupes ont un sens médical. "
             "Silhouette : 1 = bien séparés, 0 = chevauchent.", wrap=62)

        # 4) profil des clusters (heatmap) ------------------------------------
        fig, ax, L = new_fig(W * .85, H * .62, left=.07, right=.97, top=.86, bottom=.27)
        if clusters:
            if profile == "prevalence":
                P = res.profile.copy()
                P.loc["cohorte"] = res.global_prevalence
                kw = dict(cmap="YlOrRd", vmin=0, vmax=100, cbar_kws={"label": "% de patients positifs", "shrink": .85})
                title = "Profil des clusters : % de patients positifs à chaque molécule"
                cap = ("Une ligne = un cluster. Une case à 80 signifie que 80 % des patients du cluster sont positifs à "
                       "cette molécule. La ligne « cohorte » donne la moyenne de tous les patients : une molécule est "
                       "caractéristique d'un cluster quand sa case est bien plus foncée que la ligne « cohorte ».")
            else:
                P = res.zprofile.copy()
                kw = dict(cmap="vlag", center=0, cbar_kws={"label": "z-score moyen (log)", "shrink": .85})
                title = "Profil des clusters : niveau moyen d'IgE (z-score)"
                cap = ("Rouge = niveau moyen supérieur à celui de la cohorte, bleu = inférieur. Un cluster entièrement "
                       "bleu regroupe des patients peu ou pas sensibilisés.")
            body = res.profile.drop(index="bruit", errors="ignore")
            keep = body.var().sort_values(ascending=False).head(max_features).index
            peak = body[keep].idxmax()                         # cluster où chaque molécule est la plus fréquente
            rank = {c: i for i, c in enumerate(body.index)}
            keep = sorted(keep, key=lambda f: (rank[peak[f]], -body.at[peak[f], f]))     # blocs en diagonale
            sns.heatmap(P[keep], annot=(len(keep) <= 15 and len(P) <= 10), fmt=".0f", ax=ax, **kw)
            if profile == "prevalence":
                ax.axhline(len(P) - 1, color="white", lw=5)    # sépare la ligne « cohorte »
            ax.set(xlabel="", ylabel="")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor", fontsize=9)
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
            done(fig, ax, L, "4_profil", title + f"  ({len(keep)} molécules les plus discriminantes)", cap, wrap=190)
        else:
            ax.axis("off")
            ax.text(.5, .5, "Aucun cluster trouvé (tout est classé en bruit)", ha="center", fontsize=12)
            done(fig, ax, L, "4_profil", "Profil des clusters", "Tout est classé en bruit.")

        # 5) polysensibilisation ----------------------------------------------
        fig, ax, L = new_fig()
        d = pd.DataFrame({"cluster": names, "npos": res.npos.to_numpy()})
        sns.boxplot(data=d, x="cluster", y="npos", order=order, hue="cluster", palette=pal, legend=False,
                    showfliers=False, ax=ax)
        ax.set(xlabel="", ylabel="Molécules positives par patient")
        done(fig, ax, L, "5_polysensibilisation", "Polysensibilisation par cluster",
             "Nombre de molécules positives par patient (boîte = 50 % centraux, trait = médiane). Distingue les "
             "clusters « non sensibilisés » (~0) des « polysensibilisés » (élevé).")

        # 6) similarité entre clusters ----------------------------------------
        if len(clusters) >= 2:
            n = len(clusters)
            side = min(max(6.0, .75 * n + 3), 11)
            fig, ax, L = new_fig(side + 1.5, side, left=.10, right=.95, top=.86, bottom=.22)
            C = res.profile.loc[clusters].T.corr()             # corrélation des profils moléculaires
            sns.heatmap(C, annot=n <= 12, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
                        cbar_kws={"label": "corrélation des profils", "shrink": .85}, ax=ax)
            ax.set(xlabel="", ylabel="")
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
            done(fig, ax, L, "6_similarite", "Similarité entre clusters",
                 "Corrélation entre les profils moléculaires de chaque paire de clusters. Deux clusters très corrélés "
                 "(+1) se ressemblent et pourraient être fusionnés ; vers 0 ou négatif, ils décrivent des populations "
                 "bien distinctes.", wrap=int(side * 9))

        # 7) confiance d'appartenance (modèles à probabilités) ----------------
        if res.soft:
            fig, ax, L = new_fig()
            sns.histplot(x=res.probabilities.to_numpy(), hue=names, hue_order=order, palette=pal, bins=20,
                         multiple="stack", ax=ax)
            ax.set(xlabel="Probabilité d'appartenance au cluster assigné", ylabel="Patients")
            done(fig, ax, L, "7_confiance", "Confiance d'appartenance",
                 "Distribution des probabilités d'appartenance. Beaucoup de barres vers 1 = clusters nets ; un pic "
                 "autour de 0,5 = beaucoup de patients à cheval entre deux groupes, découpage moins fiable.")

        # 8) silhouette par patient ---------------------------------------------
        lab = np.asarray(res.labels)
        valid = lab != -1                                      # le bruit n'entre pas dans le calcul
        if len(set(lab[valid])) >= 2 and valid.sum() >= 3:
            from sklearn.metrics import silhouette_samples
            dm = mt.get("distance", "euclidean")
            Xv = Zs[valid].astype(bool) if dm == "jaccard" else Zs[valid]
            try:
                sv, nv = silhouette_samples(Xv, lab[valid], metric=dm), names[valid]
            except Exception:
                sv = None
            if sv is not None:
                fig, ax, L = new_fig(left=.15)
                y0 = 10
                for c in clusters:
                    sv_c = np.sort(sv[nv == c])[::-1]
                    ax.barh(np.arange(y0, y0 + len(sv_c)), sv_c, color=pal[c], height=1.0)
                    ax.text(-.01, y0 + len(sv_c) / 2, f"{c} (n={len(sv_c)})", ha="right", va="center", fontsize=8,
                            transform=ax.get_yaxis_transform())
                    y0 += len(sv_c) + 10
                ax.axvline(mt["silhouette"], color="red", ls="--", lw=1.5, label=f"score moyen = {_f(mt['silhouette'])}")
                ax.set(yticks=[], xlabel="Coefficient de silhouette", ylim=(0, y0))
                ax.legend(loc="lower right", fontsize=9)
                done(fig, ax, L, "8_silhouette", "Silhouette patient par patient",
                     "Chaque barre = un patient. Positive : le patient est proche de son cluster ; négative : plus proche "
                     "d'un autre cluster (mal classé). Les amas négatifs montrent où le découpage est le moins net.")
        return [p for p in paths if p is not None]

    def plot_components(self, key: str | None = None, res: ClusterResult | None = None, top: int = 8,
                        save: bool | None = None, show: bool | None = None) -> Path | None:
        """Modèles à composantes (NMF) : les molécules qui définissent chaque programme. -> <puce>_programmes.png"""
        res = res or self.results[key or self.KEY]
        if "H" not in res.extra:
            raise ValueError(f"Le modèle '{res.model}' n'a pas de composantes à afficher.")
        H, sizes = res.extra["H"], res.labels.value_counts()
        k = len(H)
        ncols = min(k, 4)
        nrows = math.ceil(k / ncols)
        pal = _palette(list(H.index))

        fig = Figure(figsize=(4.4 * ncols, 3.1 * nrows + 1.1))
        fig.subplots_adjust(left=.09, right=.985, top=.86 if nrows == 1 else .90, bottom=.15 if nrows == 1 else .13,
                            wspace=.85, hspace=.55)
        axes = fig.subplots(nrows, ncols, squeeze=False)
        for i, ax in enumerate(axes.ravel()):
            if i >= k:
                ax.axis("off")
                continue
            c = H.index[i]
            w = (H.loc[c] / H.loc[c].max()).sort_values(ascending=False).head(top)[::-1]
            ax.barh(w.index, w.values, color=pal[c])
            ax.tick_params(axis="y", labelsize=8)
            ax.set_xlim(0, 1.05)
            n = int(sizes.get(i, 0))
            ax.set_title(f"{c} · {n} patients ({100 * n / len(res.labels):.0f} %)", loc="left", fontweight="bold",
                         fontsize=10)
        fig.suptitle(f"{res.key} — {res.label} : molécules qui définissent chaque programme",
                     fontsize=14, fontweight="bold", y=.98)
        fig.text(.09, .02, "Barres : poids relatif de la molécule dans le programme (1 = la plus forte). Un programme est "
                 "un groupe de molécules qui montent ensemble chez les mêmes patients ;\nun patient peut en cumuler plusieurs.",
                 fontsize=9, color="dimgray", va="bottom")
        return self._finish(fig, res.key, "programmes", save, show)

    def weights(self, key: str | None = None) -> pd.DataFrame:
        """Part de chaque programme pour chaque patient (modèles à composantes). À croiser avec la clinique."""
        res = self.results[key or self.KEY]
        if "share" not in res.extra:
            raise ValueError(f"Le modèle '{res.model}' ne fournit pas de poids par programme.")
        return res.extra["share"]

    @staticmethod
    def guide():
        """Mode d'emploi des graphiques et des métriques."""
        print("COMMENT LIRE LES RÉSULTATS\n")
        for name, (title, sense, text) in METRIC_INFO.items():
            print(f"  {title} {_ARROW[sense]}\n      {textwrap.fill(text, 96, subsequent_indent='      ')}")
        print("\n  Profil (heatmap) : chaque ligne est un cluster ; une case à 80 = 80 % des patients du cluster sont"
              "\n      positifs à la molécule ; la ligne « cohorte » est la référence. Colonnes triées par cluster.")
        print("  Carte 2D : projection PCA, 1 point = 1 patient ; ne reflète que la part de variabilité indiquée sur les axes.")
        print("  Bruit : patients que l'algorithme ne rattache à aucun groupe (HDBSCAN) ou sans signal (NMF).")

    # ------------------------------------------------------------------ #
    # Meilleurs résultats
    # ------------------------------------------------------------------ #
    def _plot_result(self, key: str, res: ClusterResult, profile: str = "prevalence"):
        self.plot_clusters(key, res=res, profile=profile)
        if "H" in res.extra:
            self.plot_components(res=res)

    def show_best(self, key: str | None = None, plot: bool = True, profile: str = "prevalence",
                  verbose: bool = True, **optimize_kwargs) -> ClusterResult:
        """Relance le modèle avec les meilleurs hyperparamètres (lance optimize() si besoin), puis affiche le
        résumé détaillé et les graphiques du meilleur résultat pour cette puce."""
        key = key or self.KEY
        if key not in self.best_params:
            self.optimize(key, plot=False, **optimize_kwargs)
        res = self.fit(key, plot=False, **self.best_params[key])
        if verbose:
            self.print_summary(key)
        if plot:
            self._plot_result(key, res, profile)
        return res

    def run(self, keys: list | None = None, stability_top: int = 3, **optimize_kwargs) -> pd.DataFrame:
        """
        Pour chaque puce (toutes par défaut) : optimise le modèle puis affiche le meilleur résultat.
        Renvoie un tableau comparant le meilleur résultat de chaque puce (aussi dans self.summary_table).
        """
        rows = []
        for key in (keys or list(self.dfs)):
            print("=" * 100, f"\n{key} — {self.model.label}\n" + "=" * 100)
            try:
                self.optimize(key, stability_top=stability_top, **optimize_kwargs)
                res = self.show_best(key)
            except Exception as e:
                print(f"[{key}] échec : {str(e)[:150]}")
                rows.append({"puce": key, "modèle": self.model.label, "erreur": str(e)[:80]})
                continue
            m, best = res.metrics, self.best_params[key]
            top = self.opt_results[key].iloc[0]
            rows.append({"puce": key, "modèle": self.model.label, "hyperparamètres": str(best),
                         "k": m["n_clusters"], "% bruit": m["pct_bruit"], "plus petit cluster %": m["min_cluster_pct"],
                         "silhouette": m["silhouette"], "inertie": round(m["inertia"], 1),
                         "Davies-Bouldin": m["davies_bouldin"], "Calinski-Harabasz": m["calinski_harabasz"],
                         "BIC": m["bic"], "variance expliquée": m["evar"], "stabilité ARI": top.get("stab_ari", np.nan)})
        self.summary_table = pd.DataFrame(rows).set_index("puce").dropna(axis=1, how="all")
        print("\n" + "=" * 100 + "\nRÉCAPITULATIF PAR PUCE\n" + "=" * 100)
        print(self.summary_table.drop(columns=["hyperparamètres"], errors="ignore").round(3).to_string())
        return self.summary_table

