"""Teams of this season: league table and strength, from all matches or only from some competitions."""
import pandas as pd

from features import build_rows

SEASON = "2026-27"
# the same period for everybody: Norway plays from spring to winter, so its season starts earlier
SEASON_START = SEASON[:4] + "-07-01"


def champions(matches, season):
    return matches[(matches["competition"] == "uefa.champions") & (matches["season"] == season)]


def standings(matches, season):
    """Real table of the league phase, from the matches played until now."""
    league = champions(matches, season)
    league = league[league["stage"] == "league-phase"]
    sides = []
    for side, other in [("home", "away"), ("away", "home")]:
        sides.append(pd.DataFrame({"team": league[side], "goals": league[f"{side}_goals"],
                                   "allowed": league[f"{other}_goals"], "is_away": side == "away"}))
    t = pd.concat(sides)
    t["played"] = t["goals"].notna().astype(int)
    t["wins"] = (t["goals"] > t["allowed"]).astype(int)
    t["draws"] = (t["goals"] == t["allowed"]).astype(int)
    t["losses"] = (t["goals"] < t["allowed"]).astype(int)
    t["points"] = 3 * t["wins"] + t["draws"]
    t["away_goals"] = t["goals"].where(t["is_away"], 0)
    table = t.drop(columns="is_away").groupby("team").sum().astype(int)
    table["difference"] = table["goals"] - table["allowed"]
    order = ["points", "difference", "goals", "away_goals", "wins"]
    table = table.sort_values(order, ascending=False).reset_index()
    table["place"] = table.index + 1
    return table


def team_tables(matches):
    """Averages of this season: {'all': table, 'cl': table, 'national': table}. Elo is always from all matches."""
    rows, state = build_rows(matches)
    rows = rows[rows["match_date"] >= SEASON_START]
    parts = {"all": rows, "cl": rows[rows["competition"] == "uefa.champions"],
             "national": rows[~rows["competition"].str.startswith("uefa")]}
    names = sorted(set(champions(matches, SEASON)["home"]))
    tables = {}
    for games, part in parts.items():
        result = []
        for name in names:
            t = part[part["team"] == name]
            home, away = t[t["is_home"] == 1], t[t["is_home"] == 0]
            result.append({
                "team": name, "elo": state[name].elo,
                # how much Elo the team won or lost since 1 July, in each kind of match
                **{f"elo_{key}": p.loc[p["team"] == name, "elo_change"].sum() for key, p in parts.items()},
                "played": len(t), "wins": (t["goals"] > t["allowed"]).sum(),
                "draws": (t["goals"] == t["allowed"]).sum(), "losses": (t["goals"] < t["allowed"]).sum(),
                "attack": t["match_attack"].mean(), "defence": t["match_defence"].mean(),
                "scored": t["goals"].mean(), "allowed": t["allowed"].mean(),
                "scored_home": home["goals"].mean(), "scored_away": away["goals"].mean(),
                "allowed_home": home["allowed"].mean(), "allowed_away": away["allowed"].mean()})
        tables[games] = pd.DataFrame(result).sort_values("elo", ascending=False)
    return tables
