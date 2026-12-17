import argparse, gzip, json, os, re, time, unicodedata
from datetime import datetime, timezone
import pandas as pd
from update_live_data import get

# Capture des trios / paires / unités d'avantage numérique probables (Daily Faceoff) pour les
# équipes qui jouent aujourd'hui -> lineups/lineups_<date>.csv (une ligne par joueur x unité).
# Pas encore utilisé par le modèle: on accumule l'historique, car il ne peut pas être
# reconstitué après coup (la page ne montre que l'état du moment).
# Chaque capture est ajoutée au fichier du jour (colonne fetched_at); `df_source` dit d'où
# viennent les trios: "Last Game (...)" = rien de neuf depuis le dernier match, sinon
# projection du jour / entraînement matinal.
# Page publique (robots.txt n'interdit que /api/ et /cms/); une requête par équipe, espacées.
# Deux captures par jour (colonne `capture`):
# - "13h": run_daily.py, toutes les équipes du jour, en même temps que les picks;
# - "fermeture": fetch_odds.py --closing, les équipes des matchs qui commencent dans 30 min,
#   juste après les cotes de fermeture (trios confirmés après l'entraînement matinal).
# Usage à la main (depuis pipeline_run/, après update_live_data.py qui écrit upcoming_games.json):
#   ../.venv/bin/python ../handoff/scripts/fetch_lineups.py

TEAM_URL = "https://www.dailyfaceoff.com/teams/{slug}/line-combinations"
NEXT_DATA = re.compile(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S)


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def page_data(slug):
    html = get(TEAM_URL.format(slug=slug)).decode("utf-8")
    return json.loads(NEXT_DATA.search(html).group(1))["props"]["pageProps"]


def capture(day, games, label):
    """Capture les trios des équipes de `games` (dicts home/away/home_name/away_name)."""
    teams = {}
    for g in games:
        teams[g["home"]] = g["home_name"]
        teams[g["away"]] = g["away_name"]
    if not teams:
        print(f"{day}: aucun match, rien à capturer")
        return

    # identifiants NHL des joueurs du jour (pour relier aux prédictions sans passer par les noms)
    ids = {}
    if os.path.exists("upcoming_rows.csv"):
        r = pd.read_csv("upcoming_rows.csv", usecols=["playerId", "name", "playerTeam"]).drop_duplicates()
        ids = {(t, norm(n)): pid for pid, n, t in r.itertuples(index=False)}

    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs("lineups/raw", exist_ok=True)
    rows, raw, slugs, failed = [], {}, None, []
    for abbrev, full in sorted(teams.items()):
        try:
            if slugs is None:  # la liste des équipes est dans chaque page: on la prend sur la première
                first = page_data("seattle-kraken")
                # "nhlTeams" depuis le 2026-12-17 (avant: "sortedTeams"), mêmes champs name/slug
                teams_list = first.get("nhlTeams") or first.get("sortedTeams")
                if not teams_list:
                    raise KeyError(f"liste des équipes introuvable (clés: {sorted(first)})")
                slugs = {norm(t["name"]): t["slug"] for t in teams_list}
            slug = slugs.get(norm(full))
            if slug is None:
                raise KeyError(f"équipe introuvable chez Daily Faceoff: {full}")
            c = page_data(slug)["combinations"]
        except Exception as e:  # une équipe en échec ne doit pas faire perdre les autres
            failed.append(abbrev)
            print(f"  {abbrev}: ÉCHEC ({e})")
            continue
        raw[abbrev] = c
        for p in c["players"]:
            rows.append({
                "fetched_at": fetched_at, "capture": label, "date": day, "team": abbrev,
                "df_source": c.get("sourceName"), "df_updated_at": c.get("updatedAt"),
                "name": p["name"], "playerId": ids.get((abbrev, norm(p["name"]))),
                "df_player_id": p["playerId"], "position": p.get("positionIdentifier"),
                "category": p.get("categoryIdentifier"), "group": p.get("groupIdentifier"),
                "injury_status": p.get("injuryStatus"), "game_time_decision": p.get("gameTimeDecision"),
            })
        print(f"  {abbrev}: {len(c['players'])} joueurs | {c.get('sourceName')} | maj {c.get('updatedAt')}")
        time.sleep(2)

    if rows:
        out = pd.DataFrame(rows)
        path = f"lineups/lineups_{day}.csv"
        out.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        # page brute complète, au cas où on voudrait plus tard un champ non retenu ici
        with gzip.open(f"lineups/raw/{day}_{fetched_at[11:13]}{fetched_at[14:16]}Z.json.gz", "wt") as f:
            json.dump(raw, f)
        ev = out[out["category"] == "ev"]
        unmatched = ev[ev["playerId"].isna() & (ev["group"] != "g")]
        print(f"{len(raw)}/{len(teams)} équipes, {len(out)} lignes -> {path}"
              f" ({len(unmatched)} joueur(s) de trio/paire sans id NHL)")
    if failed:
        raise SystemExit(f"échec pour {len(failed)} équipe(s): {', '.join(failed)}")


def main():
    argparse.ArgumentParser().parse_args()
    with open("upcoming_games.json") as f:
        up = json.load(f)
    capture(up["date"], up["games"], "13h")


if __name__ == "__main__":
    main()
