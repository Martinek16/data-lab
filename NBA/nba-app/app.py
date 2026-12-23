"""Website for the whole project.

python nba-app/app.py   ->   http://127.0.0.1:5000

It shows the saved data at once and downloads new data in the background.
"""
import pickle
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
from flask import Flask, abort, render_template, request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path += [str(ROOT / "nba-model"), str(ROOT / "nba-players")]
import with_without as ww
from features import DB, GAME_FEATURES, name_key
from player_bets import defense_by_position
from results import grade
from team_bets import count_wins, line_results

DATA = HERE / "today.pkl"
UPDATE_AFTER = 30 * 60   # seconds, older data are downloaded again when somebody opens a page

app = Flask(__name__)
app.json.sort_keys = False

TEAMS = pd.read_csv(ROOT / "nba-data" / "nba.data.csv").set_index("abbr").to_dict("index")
for info in TEAMS.values():   # "Boston Celtics" -> "Celtics"
    for start in (info["city"], "Golden State", "LA"):
        info["short"] = info["name"].removeprefix(start + " ")
        if info["short"] != info["name"]:
            break

STATS = ["min", "pts", "reb", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "plus_minus",
         "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "q1", "q2", "q3", "q4"]


SHOTS = [("fg", "fgm", "fga"), ("fg3", "fg3m", "fg3a"), ("ft", "ftm", "fta")]

# columns of the big tables: (key, name, format)
ATTACK = [("record", "Record", "text"), ("scored", "Points", "num"), ("points", "Total points", "num"),
          ("margin", "Margin", "signed"), ("fg", "FG", "percent"), ("fg3", "3P", "percent"),
          ("ft", "FT", "percent"), ("reb", "Rebounds", "num"), ("oreb", "Offensive", "num"),
          ("ast", "Assists", "num"), ("tov", "Turnovers", "num"), ("q1", "Q1", "num"),
          ("q2", "Q2", "num"), ("q3", "Q3", "num"), ("q4", "Q4", "num")]
DEFENSE = [("allowed", "Points", "num"), ("opp_fg", "FG", "percent"), ("opp_fg3", "3P", "percent"),
           ("opp_reb", "Rebounds", "num"), ("opp_ast", "Assists", "num"), ("opp_tov", "Turnovers", "num"),
           ("stl", "Our steals", "num"), ("blk", "Our blocks", "num"), ("to_G", "To guards", "num"),
           ("to_F", "To forwards", "num"), ("to_C", "To centers", "num"),
           ("covered", "Handicap covered", "text"), ("over", "Went over", "text")]
PLAYER = [("games", "Games", "text"), ("min", "Min", "num"), ("pts", "Pts", "num"), ("reb", "Reb", "num"),
          ("oreb", "Off", "num"), ("dreb", "Def", "num"), ("ast", "Ast", "num"), ("stl", "Stl", "num"),
          ("blk", "Blk", "num"), ("tov", "Tov", "num"), ("pf", "Fouls", "num"), ("fg", "FG", "percent"),
          ("fg3", "3P", "percent"), ("ft", "FT", "percent"), ("plus_minus", "+/\u2212", "signed"),
          ("q1", "Q1", "num"), ("q2", "Q2", "num"), ("q3", "Q3", "num"), ("q4", "Q4", "num")]
KINDS = {"winner": "Winner", "handicap": "Our spread", "total": "Our total",
         "pts": "Player points", "reb": "Player rebounds", "ast": "Player assists"}
LOW_IS_BEST = {"allowed", "tov", "pf", "opp_fg", "opp_fg3", "opp_reb", "opp_ast", "to_G", "to_F", "to_C"}


def add_percent(row, start=""):
    for name, made, tried in SHOTS:
        row[start + name] = row[start + made] / row[start + tried] if row[start + tried] else None
    return row


def add_ranks(rows, columns):
    """row["rank"] = place of the team or player for every column, 1 is the best"""
    table = pd.DataFrame(rows)
    numbers = [key for key, _, kind in columns if kind != "text"]
    ranks = {key: table[key].astype(float).rank(ascending=key in LOW_IS_BEST, method="min") for key in numbers}
    for i, row in enumerate(rows):
        row.setdefault("rank", {}).update(
            {key: int(ranks[key][i]) for key in numbers if ranks[key][i] == ranks[key][i]})


def make_players(box, value, player_info):
    """Averages of every player this season."""
    rows = []
    last = box.drop_duplicates("player_id", keep="last").set_index("player_id")
    averages = box.groupby("player_id")[STATS].mean()
    count = box.groupby("player_id").size()
    for player_id, row in averages.sort_values("pts", ascending=False).iterrows():
        name, team = last.loc[player_id, "player_name"], last.loc[player_id, "team"]
        rows.append(add_percent({"id": int(player_id), "name": name, "team": team,
                                 "key": name_key(name), "games": int(count[player_id]),
                                 "position": (player_info.get(player_id) or {}).get("position") or "",
                                 "value": value.get((name, team)), **row.to_dict()}))
    add_ranks([p for p in rows if p["min"] >= 20], PLAYER)
    return rows


def make_team_games(games, box, odds, positions):
    """{team: table with one row per game: result, bookmaker lines, own and opponent stats}"""
    own = box.groupby(["team", "game_id"], as_index=False)[STATS].sum()
    opponent = own.rename(columns={c: "opp_" + c for c in STATS}).rename(columns={"team": "opp"})
    # points by position, then moved from the team that scored to the team that allowed them
    positional = (box.assign(group="to_" + box["player_id"].map(positions).astype(str))
                  .pivot_table(index=["team", "game_id"], columns="group", values="pts", aggfunc="sum")
                  .reset_index().rename(columns={"team": "opp"}))
    positional = positional[["opp", "game_id", "to_G", "to_F", "to_C"]].fillna(0)
    return {team: line_results(games, odds, team)
            .merge(own[own["team"] == team].drop(columns="team"), on="game_id")
            .merge(opponent, on=["game_id", "opp"]).merge(positional, on=["game_id", "opp"])
            for team in TEAMS}


def team_row(df):
    """Averages of some games of one team."""
    def count(values):
        won, played = count_wins(values)
        return f"{won}-{played - won}"

    row = df.drop(columns=["game_id", "game_date", "opp", "where"]).mean().to_dict()
    row.update(record=count(df["margin"]), covered=count(df["beat_spread"]), over=count(df["beat_total"]))
    return add_percent(add_percent(row), "opp_")


def make_teams(team_games):
    """Averages of every team this season."""
    rows = []
    for team, df in team_games.items():
        win = df["margin"] > 0
        rows.append({**team_row(df), "team": team, "wins": win.mean(),
                     "home": team_row(df[df["where"] == "home"]), "away": team_row(df[df["where"] == "away"]),
                     "last10": team_row(df.tail(10)), "form": [
                         {"result": "W" if g.margin > 0 else "L", "game_id": g.game_id,
                          "text": f"{g.game_date}: {g.scored}:{g.allowed} {'vs' if g.where == 'home' else '@'} {g.opp}"}
                         for g in df.tail(5).itertuples()]})
    add_ranks(rows, ATTACK + DEFENSE)
    rows.sort(key=lambda t: (t["wins"], t["margin"]), reverse=True)
    for conference in ("East", "West"):   # place in the conference decides about the playoffs
        for place, t in enumerate([t for t in rows if TEAMS[t["team"]]["conference"] == conference], 1):
            t["seed"] = place
    return rows


def summary(df):
    """Won, played, what we said and profit of a group of picks"""
    counted = df[df["won"].notna()]
    return {"won": int(counted["won"].sum()), "played": len(counted),
            "share": counted["won"].mean() if len(counted) else None,
            "said": counted["model"].mean() if len(counted) else None,
            "profit": counted["profit"].mean() if counted["profit"].notna().any() else None}


def load():
    """Reads all the data. Called at the start and after every update."""
    global TODAY, VERSION, games, box, injuries, player_info
    global TEAM_GAMES, PLAYERS, TEAM_STATS, BY_ID, BY_TEAM, BY_NAME, GRADED, TESTED
    version = DATA.stat().st_mtime
    today = pickle.loads(DATA.read_bytes())   # our own file from nba-model/today.py
    new_games, new_box = ww.load_season()
    con = sqlite3.connect(DB, timeout=60)
    report = pd.read_sql("SELECT * FROM injuries WHERE report = (SELECT MAX(report) FROM injuries)", con)
    odds = pd.read_sql("SELECT * FROM odds", con)
    picks = pd.read_sql("SELECT * FROM picks", con)
    info = pd.read_sql("SELECT * FROM players", con).set_index("player_id").to_dict("index")
    con.close()
    _, positions = defense_by_position(new_games, new_box)
    value = ww.value_table(new_games, new_box).set_index(["player", "team"])["value"].to_dict()
    team_games = make_team_games(new_games, new_box, odds, positions)
    players = make_players(new_box, value, info)
    team_stats = make_teams(team_games)
    graded = grade(picks, new_games, new_box)

    # everything is ready, now the pages can use it
    TODAY, VERSION, games, box, injuries, player_info = today, version, new_games, new_box, report, info
    TEAM_GAMES, PLAYERS, TEAM_STATS, GRADED = team_games, players, team_stats, graded
    BY_ID = {p["id"]: p for p in players}
    BY_TEAM = {t["team"]: t for t in team_stats}
    BY_NAME = {(p["name"], p["team"]): p["id"] for p in players}
    TESTED = {kind: summary(graded[graded["kind"] == kind]) for kind in KINDS}


# ---------- new data ----------

update = {"running": False, "failed": False, "last": 0}
update_lock = threading.Lock()


def run_update():
    try:
        subprocess.run([sys.executable, ROOT / "run_all.py", "today"], check=True)
        load()
        update["failed"] = False
    except Exception as error:   # no internet or a changed page: the old data stay
        print("update failed:", error)
        update["failed"] = True
    update["running"] = False


def update_if_old():
    with update_lock:
        if request.endpoint == "static" or update["running"] or time.time() - update["last"] < UPDATE_AFTER:
            return
        update.update(running=True, last=time.time())
    threading.Thread(target=run_update, daemon=True).start()


@app.route("/status")
def status():
    saved = time.strftime("%d.%m. %H:%M", time.localtime(VERSION))
    text = ""
    if update["running"]:
        text = f"Loading new data and playing all games again, about two minutes. Until then you see data from {saved}."
    elif update["failed"]:
        text = f"New data could not be loaded. You see data from {saved}."
    return {"running": update["running"], "text": text, "version": VERSION}


@app.context_processor
def for_all_pages():
    return {"team_info": TEAMS, "date": TODAY["date"], "tested": TESTED, "version": VERSION}


@app.template_filter("percent")
def percent(x):
    return "-" if x is None or x != x else f"{x * 100:.0f}%"


@app.template_filter("num")
def num(x, digits=1):
    return "-" if x is None or x != x else f"{x:.{digits}f}"


@app.template_filter("signed")
def signed(x, digits=1):
    return "-" if x is None or x != x else f"{x:+.{digits}f}".replace("-", "\u2212")


def team_injuries(team):
    """Injury report without players who are only in the G League."""
    report = injuries[(injuries["team"] == team) & ~injuries["reason"].str.startswith("GLeague")]
    return [{**r, "reason": r["reason"].replace("Injury / Illness - ", ""),
             "id": next((p["id"] for p in PLAYERS if p["team"] == team and p["key"] == name_key(r["player"])), None)}
            for r in report.to_dict("records")]


@app.route("/")
def index():
    return render_template("index.html", page="games", games=TODAY["games"], stats=BY_TEAM)


@app.route("/game/<home>")
def game(home):
    g = next((g for g in TODAY["games"] if g["home_team"] == home), None)
    if g is None:
        abort(404)
    sides = []
    for team in (g["away_team"], home):
        lines = [p for p in TODAY["players"].values() if p["game_id"] == g["game_id"] and p["team"] == team]
        sides.append({"team": team, "injuries": team_injuries(team),
                      "players": sorted(lines, key=lambda p: p["periods"][0]["expected"], reverse=True)})
    return render_template(
        "game.html", page="games", g=g, sides=sides, bets=[b for b in TODAY["bets"] if b["id"].startswith(home)],
        lines=[x for x in TODAY["lines"] if x["home"] == home], away=BY_TEAM[g["away_team"]], home=BY_TEAM[home],
        rest={t.team: t.rest for t in TODAY["teams"].itertuples()})


@app.route("/ticket")
def ticket():
    return render_template("ticket.html", page="ticket", bets={b["id"]: b for b in TODAY["bets"]},
                           lines=TODAY["lines"], games=TODAY["games"])


@app.route("/results")
def results():
    days = sorted(GRADED["game_date"].unique(), reverse=True)
    if not days:
        return render_template("results.html", page="results", days=[])
    day = request.args.get("day")
    if day not in days:
        day = days[0]
    last = GRADED[GRADED["game_date"].isin(days[:14])]
    rows = [(name, TESTED[kind], summary(last[last["kind"] == kind])) for kind, name in KINDS.items()]
    chances = []
    for low, high in [(50, 60), (60, 65), (65, 70), (70, 75), (75, 80), (80, 100)]:
        part = GRADED[(GRADED["model"] >= low / 100) & (GRADED["model"] < high / 100)]
        chances.append((f"{low}-{high}%", summary(part[part["player_id"] == 0]), summary(part[part["player_id"] > 0])))
    cards = []
    for _, g in GRADED[GRADED["game_date"] == day].groupby("game_id"):
        first = g.iloc[0]
        cards.append({"home": first["home_team"], "away": first["away_team"], "home_pts": first["home_pts"],
                      "away_pts": first["away_pts"], "game_id": first["game_id"], "before": first["saved"] == "before",
                      "picks": g.astype(object).where(g.notna(), None).to_dict("records")})
    return render_template("results.html", page="results", days=days, day=day, rows=rows, chances=chances,
                           cards=cards, profit=TESTED["winner"]["profit"], before=int((GRADED["saved"] == "before").sum()))


@app.route("/predictions")
def predictions():
    season, start, cup = TODAY["season"], TODAY["season_start"], TODAY["cup"]
    table = season.assign(before=start["title"], wins_before=start["wins"]).sort_values(
        ["title", "wins"], ascending=False)
    return render_template("predictions.html", page="predictions", stats=BY_TEAM, playoffs=TODAY["bracket"],
                           cup_games=TODAY["cup_bracket"], next_games=TODAY["next_games"].to_dict("records"),
                           season=table.reset_index().to_dict("records"),
                           cup=cup.sort_values("title", ascending=False).reset_index().to_dict("records"))


@app.route("/teams")
def teams():
    return render_template("teams.html", page="teams", teams=TEAM_STATS)


@app.route("/team/<abbr>")
def team(abbr):
    if abbr not in TEAMS:
        abort(404)
    return render_template(
        "team.html", page="teams", abbr=abbr, t=BY_TEAM[abbr], injuries=team_injuries(abbr),
        roster=[p for p in PLAYERS if p["team"] == abbr],
        attack_columns=ATTACK, defense_columns=DEFENSE,
        next_game=next((g for g in TODAY["games"] if abbr in (g["home_team"], g["away_team"])), None),
        results=TEAM_GAMES[abbr].iloc[::-1].to_dict("records"))


@app.route("/players")
def players():
    return render_template("players.html", page="players", players=PLAYERS)


def win_chance(team, player_id, name):
    """Chance of the team to win today with and without this player."""
    game = next((g for g in TODAY["games"] if team in (g["home_team"], g["away_team"])), None)
    if game is None:
        return None
    home = game["home_team"] == team
    rows = TODAY["teams"]
    is_out = name in rows[rows["team"] == team].iloc[0]["missing_names"]
    points = box[box["player_id"] == player_id]["pts"].tail(10).mean()

    def chance(missing_change):
        changed = pd.DataFrame([game])[GAME_FEATURES].astype(float)
        changed["missing_diff"] += missing_change if home else -missing_change
        p = TODAY["model"].predict_proba(changed)[0, 1]
        # our realistic chance, moved as much as the model moves without him
        odds = game["prob"] / (1 - game["prob"]) * p / (1 - p) * (1 - game["prob_alone"]) / game["prob_alone"]
        p = odds / (1 + odds)
        return p if home else 1 - p

    return {"with": chance(-points if is_out else 0), "without": chance(0 if is_out else points)}


def split_dict(table):
    """Table with rows 'with him' / 'without him' -> dictionary for the template"""
    return {key: table.loc[key + " him"].to_dict() if key + " him" in table.index else None
            for key in ("with", "without")}


@app.route("/player/<int:player_id>")
def player(player_id):
    p = BY_ID.get(player_id)
    if p is None:
        abort(404)
    team = p["team"]
    mine = box[box["player_id"] == player_id].merge(
        games[["game_id", "home_team", "away_team", "home_pts", "away_pts"]], on="game_id")
    mine["home"] = mine["team"] == mine["home_team"]
    mine["opp"] = mine["away_team"].where(mine["home"], mine["home_team"])
    mine["margin"] = (mine["home_pts"] - mine["away_pts"]).where(mine["home"], mine["away_pts"] - mine["home_pts"])

    def averages(df):
        return add_percent({**df[STATS].mean().to_dict(), "games": len(df)}) if len(df) else None

    rows = [("Season", p), ("Last 10", averages(mine.tail(10))), ("Last 5", averages(mine.tail(5))),
            ("Home", averages(mine[mine["home"]])), ("Away", averages(mine[~mine["home"]]))]
    split = ww.split_games(games, box, player_id, team)
    mates = ww.teammates_change(split, box, team, player_id)
    return render_template(
        "player.html", page="players", p=p, info=player_info.get(player_id) or {}, columns=PLAYER,
        rows=[(name, row) for name, row in rows if row],
        status=next((i for i in team_injuries(team) if i["id"] == player_id), None),
        last=mine.sort_values("game_date", ascending=False).to_dict("records"),
        team_split=split_dict(ww.team_with_without(split)), chance=win_chance(team, player_id, p["name"]),
        mates=[{**m, "id": BY_NAME.get((m["player_name"], team))}
               for m in mates.head(6).reset_index().to_dict("records")])


# ---------- small pages that open from the bottom ----------

@app.route("/stats/<game_id>/<int:player_id>")
def player_game(game_id, player_id):
    row = box[(box["game_id"] == game_id) & (box["player_id"] == player_id)]
    if row.empty:
        abort(404)
    return render_template("sheet_player.html", s=add_percent(row.iloc[0].to_dict()),
                           g=games[games["game_id"] == game_id].iloc[0].to_dict())


@app.route("/box/<game_id>")
def box_score(game_id):
    g = games[games["game_id"] == game_id]
    if g.empty:
        abort(404)
    g = g.iloc[0].to_dict()
    rows = box[box["game_id"] == game_id].sort_values("min", ascending=False)
    sides = [(t, rows[rows["team"] == t].to_dict("records"), rows[rows["team"] == t][STATS].sum().to_dict())
             for t in (g["away_team"], g["home_team"])]
    return render_template("sheet_box.html", g=g, sides=sides)


if not DATA.exists():   # the first time
    subprocess.run([sys.executable, ROOT / "run_all.py", "today"], check=True)
load()

if __name__ == "__main__":
    app.before_request(update_if_old)
    app.run()
