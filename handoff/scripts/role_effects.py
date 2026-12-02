import pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom

# Combien de tirs vaut le rôle du soir (trio, unité d'avantage numérique), en plus de ce que
# le modèle sait déjà (temps de glace et usage en AN des matchs précédents) ?
# - mu de base: modèle de recherche (nb_params_sm.pkl + scaler.pkl), entraîné sur 2008-2023;
# - effets des rôles: GLM binomial négatif avec mu de base en offset, estimé sur 2008-2023,
#   évalué sur 2024-2025 (hors échantillon pour le modèle comme pour les effets).
# Le rôle vient de roles.csv (build_roles.py), mesuré pendant le match: c'est le rôle qu'un
# alignement parfaitement connu à l'avance donnerait, donc une borne haute de ce que vaudront
# les trios probables (qui se trompent parfois). Le match sans avantage numérique pour l'équipe
# n'est pas connu à l'avance: on y garde la dernière unité connue du joueur.
# Usage (depuis pipeline_run/): ../.venv/bin/python ../handoff/scripts/role_effects.py

SLOT_INDEX = {"F1": 1, "F2": 2, "F3": 3, "F4": 4, "D1": 1, "D2": 2, "D3": 3}


def load():
    with open("nb_params_sm.pkl", "rb") as f:
        nb = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    feats = nb["features"]
    feats = [c for c in feats if c not in ("const", "intercept")]
    cols = ["playerId", "gameId", "season", "position", "target_shots"] + feats
    df = pd.read_csv("model_all_clean.csv", usecols=lambda c: c in cols, low_memory=False)
    X = sm.add_constant(scaler.transform(df[feats].values), has_constant="add")
    df["mu_base"] = np.exp(X @ np.asarray(nb["beta"]))
    roles = pd.read_csv("roles.csv", usecols=["playerId", "gameId", "ev_slot", "pp_unit", "prev_ev_slot", "prev_pp_known"])
    df = df.merge(roles, on=["playerId", "gameId"], how="inner")
    return df, float(nb["alpha"])


def design(df):
    d = df.dropna(subset=["prev_ev_slot", "prev_pp_known"]).copy()
    d["pos"] = np.where(d["position"] == "D", "D", "F")
    # PP du soir: unité réelle, sauf match sans AN -> dernière unité connue
    d["pp_now"] = np.where(d["pp_unit"] == "no_pp", d["prev_pp_known"], d["pp_unit"])
    d["pp_move"] = d["prev_pp_known"] + ">" + d["pp_now"]
    # changement de trio/paire: + = promotion (ex. F3 -> F2 = +1), borné à ±2
    move = d["prev_ev_slot"].map(SLOT_INDEX) - d["ev_slot"].map(SLOT_INDEX)
    d["ev_move"] = d["pos"] + move.clip(-2, 2).astype(int).map(lambda m: f"{m:+d}")
    d["ev_now"] = d["ev_slot"]
    # rôle du match précédent seulement: connu avant le match, sans alignement du soir
    d["prev_ev"] = d["pos"] + "_" + d["prev_ev_slot"]
    d["prev_pp"] = d["pos"] + "_" + d["prev_pp_known"]
    return d


def dummies(d, cats):
    # référence: rôle inchangé (F+0 / D+0, PP1>PP1 etc. regroupés dans la référence via drop)
    X = pd.get_dummies(d[cats], drop_first=False, dtype=float)
    ref = [c for c in X.columns if c in ("ev_move_F+0", "ev_move_D+0", "pp_move_none>none", "ev_now_F4", "ev_now_D3",
                                         "prev_ev_F_F4", "prev_ev_D_D3", "prev_pp_F_none", "prev_pp_D_none")]
    return X.drop(columns=ref)


def fit(d, cols, alpha, train):
    X = dummies(d, cols)
    X = sm.add_constant(X, has_constant="add")
    m = sm.GLM(d.loc[train, "target_shots"], X[train], family=sm.families.NegativeBinomial(alpha=alpha),
               offset=np.log(d.loc[train, "mu_base"])).fit()
    mu = d["mu_base"] * np.exp(X.values @ m.params.values)
    return m, mu


def scores(y, mu, alpha):
    r = 1 / alpha
    ll = -nbinom.logpmf(y, r, r / (r + mu)).mean()
    br = {t: ((1 - nbinom.cdf(t - 1, r, r / (r + mu)) - (y >= t)) ** 2).mean() for t in (2, 3, 4)}
    return ll, br


def main():
    df, alpha = load()
    d = design(df)
    train, test = d["season"] <= 2023, d["season"].isin([2024, 2025])
    print(f"{train.sum()} joueur-matchs d'entraînement, {test.sum()} de test | alpha {alpha:.4f}")

    print("\n=== Changements de rôle: fréquence et tirs réels / mu de base (test 2024-2025) ===")
    t = d[test]
    for c in ["ev_move", "pp_move"]:
        g = t.groupby(c).agg(n=("target_shots", "size"), mu=("mu_base", "mean"), y=("target_shots", "mean"))
        g["ratio"] = g["y"] / g["mu"]
        g["part"] = g["n"] / len(t)
        print(g.sort_values("n", ascending=False).round(3).to_string(), "\n")

    results = {}
    for name, cols in [("base", None), ("rôle précédent (avant match)", ["prev_ev", "prev_pp"]),
                       ("changements", ["ev_move", "pp_move"]),
                       ("changements + rôle du soir", ["ev_move", "pp_move", "ev_now"])]:
        if cols is None:
            mu = d["mu_base"]
        else:
            m, mu = fit(d, cols, alpha, train)
            results[name] = m
        ll, br = scores(d.loc[test, "target_shots"].values, mu[test].values, alpha)
        print(f"{name:28s} test: log loss {ll:.5f} | Brier 2+ {br[2]:.5f} 3+ {br[3]:.5f} 4+ {br[4]:.5f}")

    m = results["changements"]
    print("\n=== Effets estimés (multiplicateur de mu, entraînement 2008-2023) ===")
    eff = pd.DataFrame({"mult": np.exp(m.params), "ic_bas": np.exp(m.conf_int()[0]), "ic_haut": np.exp(m.conf_int()[1])})
    print(eff.round(3).to_string())


if __name__ == "__main__":
    main()
