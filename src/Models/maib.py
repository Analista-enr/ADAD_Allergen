from BASIQ import *

"""
FAMILLES : regroupement des molécules en familles, à passer à Base(..., families=FAMILLES).

C'est une PROPOSITION de départ, construite à partir des clusters vus dans les matrices de corrélation
(ISAC_V1, ISAC_V2, ALEX) et de ma connaissance des allergènes. À relire et corriger avec ton expertise.

Règles de fonctionnement (voir Base._prepare) :
  - une famille = une variable, égale au MAX des valeurs de ses molécules (positive si une molécule l'est) ;
  - les noms absents d'une puce sont ignorés : un même dictionnaire sert pour ISAC_V1, ISAC_V2 et ALEX ;
  - ATTENTION : quand `families` est donné, les molécules qui n'apparaissent dans aucune famille sont
    ÉCARTÉES du clustering. Utilise non_assignees() pour les repérer.
  - les extraits entiers d'ALEX (Dau_c, Cyn_d, Bos_d_milk...) ne sont volontairement pas listés.
"""

FAMILLES = {
    # --- pollens / aliments végétaux ---
    "PR10": ["Bet_v_1", "Aln_g_1", "Cor_a_1.0101", "Cor_a_1.0103", "Cor_a_1.0401", "Mal_d_1", "Pru_p_1",
             "Act_d_8", "Gly_m_4", "Ara_h_8", "Api_g_1", "Dau_c_1", "Fag_s_1", "Fra_a_1+3"],
    "LTP": ["Pru_p_3", "Mal_d_3", "Act_d_10", "Art_v_3", "Ara_h_9", "Cor_a_8", "Jug_r_3", "Pla_a_3",
            "Api_g_2", "Par_j_2", "Ole_e_7"],
    "Profilines": ["Bet_v_2", "Phl_p_12", "Hev_b_8", "Mer_a_1", "Cuc_m_2"],
    "Polcalcines": ["Bet_v_4", "Phl_p_7"],
    "Graminees": ["Phl_p_1", "Phl_p_2", "Phl_p_4", "Phl_p_5", "Phl_p_6", "Cyn_d_1", "Lol_p_1"],
    "Oleacees": ["Ole_e_1", "Fra_e_1"],
    "Cupressacees": ["Cry_j_1", "Cup_a_1"],
    "Latex": ["Hev_b_1", "Hev_b_3", "Hev_b_5", "Hev_b_6"],

    # --- protéines de stockage des graines (arachide, soja, fruits à coque) ---
    "Stockage_7S_11S": ["Ara_h_1", "Ara_h_3", "Gly_m_5", "Gly_m_6", "Cor_a_9", "Cor_a_11", "Ana_o_2",
                        "Jug_r_2", "Jug_r_4", "Jug_r_6"],
    "Albumines_2S": ["Ara_h_2", "Ara_h_6", "Jug_r_1", "Cor_a_14", "Ana_o_3"],

    # --- aliments d'origine animale ---
    "Lait": ["Bos_d_4", "Bos_d_5", "Bos_d_8"],
    "Oeuf": ["Gal_d_1", "Gal_d_2", "Gal_d_3"],
    "Poissons": ["Clu_h_1", "Cyp_c_1"],
    "Tropomyosines": ["Pen_m_1", "Ani_s_3", "Der_p_10", "Bla_g_7", "Blo_t_10"],
    "Arginine_kinases": ["Pen_m_2", "Bla_g_9", "Der_p_20"],

    # --- acariens, animaux, venins ---
    "Acariens": ["Der_p_1", "Der_p_2", "Der_f_1", "Der_f_2", "Der_p_23", "Lep_d_2", "Gly_d_2"],
    "Serum_albumines": ["Bos_d_6", "Can_f_3", "Equ_c_3", "Fel_d_2"],
    "Lipocalines": ["Equ_c_1", "Fel_d_4", "Mus_m_1", "Can_f_1", "Can_f_2", "Can_f_4", "Can_f_6"],
    "Chat_chien_majeurs": ["Fel_d_1", "Can_f_Fd1"],
    "Venins": ["Pol_d_5", "Ves_v_5", "Api_m_10"],
}


def non_assignees(columns, familles=FAMILLES):
    """Molécules présentes dans les données mais dans aucune famille (donc écartées du clustering).

        non_assignees(Base("kmeans").get_data("ALEX").columns)
    """
    deja = {m for mols in familles.values() for m in mols}
    return sorted(c for c in columns if c not in deja)


def doublons(familles=FAMILLES):
    """Molécules listées dans plusieurs familles (elles compteraient deux fois)."""
    vues, dup = {}, {}
    for f, mols in familles.items():
        for m in mols:
            vues.setdefault(m, []).append(f)
    return {m: fs for m, fs in vues.items() if len(fs) > 1}



from BASIQ import Base

# Base("hdbscan").run()                       # optimise + affiche le meilleur résultat sur TOUTES les puces
print("B")
# Base("hdbscan", key="ALEX").run()          # une seule puce
# Base("bernoulli", families=FAMILLES).run() # sur des familles de molécules
#
# # pas à pas
# b = Base("kmeans", key="ISAC_V2")
# b.optimize()      # tableau + 6 graphiques d'évolution (silhouette, inertie, Davies-Bouldin, Calinski-Harabasz...)
# b.show_best()     # résumé texte + graphique détaillé du meilleur modèle
# b.fit(n_clusters=5)   # un essai à la main