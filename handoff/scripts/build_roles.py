import numpy as np
import pandas as pd

# Rôle réel de chaque joueur à chaque match (2008 -> aujourd'hui), reconstitué à partir du
# temps de glace MoneyPuck -> roles.csv. Sert à mesurer ce que vaut un rôle (trio, unité
# d'avantage numérique) en tirs, et plus tard de point de comparaison pour les trios
# probables de Daily Faceoff (lineups/).
# - ev_slot: rang du temps à 5 contre 5 dans l'équipe ce soir-là, par groupe de position:
#   attaquants 1-3 -> F1, 4-6 -> F2, 7-9 -> F3, 10+ -> F4; défenseurs 1-2 -> D1, 3-4 -> D2, 5+ -> D3.
#   Approximation: les trios ne sont pas parfaitement ordonnés par temps de glace.
# - pp_unit: rang du temps à 5 contre 4 dans l'équipe: 1-5 -> PP1, 6-10 -> PP2, sinon "none";
#   "no_pp" si l'équipe a eu moins d'une minute à 5 contre 4 dans le match (rang sans sens).
# - prev_*: rôle au match précédent du joueur (même saison), pour mesurer les changements.
# Rôle mesuré pendant le match: il reflète aussi ce qui s'y passe (blessure en cours de match,
# écart au score). Un rang dans l'équipe plutôt qu'un temps absolu limite cet effet.
# Usage (depuis pipeline_run/): ../.venv/bin/python ../handoff/scripts/build_roles.py

MIN_TEAM_PP = 60  # secondes à 5 contre 4 pour l'équipe dans le match


def main():
    cols = ["playerId", "name", "gameId", "season", "playerTeam", "gameDate", "position", "situation", "icetime"]
    df = pd.read_csv("reduced_shots.csv", usecols=cols, low_memory=False)
    df = df[df["situation"].isin(["all", "5on5", "5on4"])]
    w = df.pivot_table(index=["playerId", "gameId"], columns="situation", values="icetime", aggfunc="first")
    base = df[df["situation"] == "all"].drop(columns=["situation", "icetime"]).set_index(["playerId", "gameId"])
    r = base.join(w).reset_index()
    r = r[r["all"] > 0].rename(columns={"all": "toi", "5on5": "toi_5on5", "5on4": "toi_5on4"})
    r[["toi_5on5", "toi_5on4"]] = r[["toi_5on5", "toi_5on4"]].fillna(0)

    r["pos_group"] = np.where(r["position"] == "D", "D", "F")
    r["ev_rank"] = r.groupby(["gameId", "playerTeam", "pos_group"])["toi_5on5"].rank(ascending=False, method="first")
    f_slot = np.select([r["ev_rank"] <= 3, r["ev_rank"] <= 6, r["ev_rank"] <= 9], ["F1", "F2", "F3"], "F4")
    d_slot = np.select([r["ev_rank"] <= 2, r["ev_rank"] <= 4], ["D1", "D2"], "D3")
    r["ev_slot"] = np.where(r["pos_group"] == "D", d_slot, f_slot)

    team_pp = r.groupby(["gameId", "playerTeam"])["toi_5on4"].transform("max")
    r["pp_rank"] = r.groupby(["gameId", "playerTeam"])["toi_5on4"].rank(ascending=False, method="first")
    r["pp_unit"] = np.select([team_pp < MIN_TEAM_PP, (r["pp_rank"] <= 5) & (r["toi_5on4"] > 0),
                              (r["pp_rank"] <= 10) & (r["toi_5on4"] > 0)], ["no_pp", "PP1", "PP2"], "none")
    # part du temps à 5 contre 4 de l'équipe (le joueur le plus utilisé = 1)
    r["pp_share"] = np.where(team_pp > 0, r["toi_5on4"] / team_pp.replace(0, np.nan), 0.0)

    r = r.sort_values(["playerId", "gameDate", "gameId"])
    g = r.groupby(["playerId", "season"])
    for c in ["ev_slot", "pp_unit", "pp_share"]:
        r[f"prev_{c}"] = g[c].shift(1)
    # dernier rôle d'avantage numérique connu, en sautant les matchs sans avantage numérique
    pp_known = r["pp_unit"].where(r["pp_unit"] != "no_pp")
    r["prev_pp_known"] = pp_known.groupby([r["playerId"], r["season"]]).transform(lambda s: s.shift(1).ffill())

    out = r[["playerId", "name", "gameId", "season", "playerTeam", "gameDate", "position", "toi", "toi_5on5",
             "toi_5on4", "ev_rank", "ev_slot", "pp_rank", "pp_unit", "pp_share",
             "prev_ev_slot", "prev_pp_unit", "prev_pp_known", "prev_pp_share"]]
    out.to_csv("roles.csv", index=False)
    print(f"{len(out)} joueur-matchs, saisons {out['season'].min()}-{out['season'].max()} -> roles.csv")
    print(out.groupby("pos_group" if "pos_group" in out else r["pos_group"])["ev_slot"].value_counts().unstack(fill_value=0))
    print(out["pp_unit"].value_counts())


if __name__ == "__main__":
    main()
