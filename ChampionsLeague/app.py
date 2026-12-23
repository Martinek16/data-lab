"""Small website with the predictions. It shows what predict.py saved.

python app.py   ->   http://127.0.0.1:5001
"""
import json
import math
from pathlib import Path

from flask import Flask, render_template, request

FILE = Path(__file__).resolve().parent / "predictions.json"
if not FILE.exists():
    raise SystemExit("No predictions yet. Run load_matches.py and predict.py first.")
data = json.loads(FILE.read_text(encoding="utf-8"))     # restart the app after predict.py
info = data["info"]

app = Flask(__name__)
ROUNDS = ["top 8", "top 24", "last 16", "quarter", "semi", "final", "winner"]
VIEWS = {"now": "Prediction now", "start": "Start of the season"}
GAMES = {"all": "All matches", "cl": "Champions League", "national": "National league"}


def chosen(name, options):
    """Value from the address, or the first option if somebody writes something else."""
    value = request.args.get(name)
    return value if value in options else next(iter(options))


@app.template_filter("percent")
def percent(x, digits=0):
    """0.0004 is shown as '< 1 %', because it is not impossible."""
    step = 0.01 / 10 ** digits      # smallest number we can show
    if 0 < x < step:
        return f"< {step * 100:.{digits}f} %"
    if 1 - step < x < 1:
        return f"> {100 - step * 100:.{digits}f} %"
    return f"{x:.{digits}%}".replace("%", " %")


@app.template_filter("number")
def number(x):
    """Teams without a national league in the data have no averages."""
    return "-" if math.isnan(x) else f"{x:.2f}"


@app.route("/")
def index():
    view = chosen("view", VIEWS)
    table = data["views"][view]["table"]
    # change since the start of the season in percentage points, only for the prediction now
    start = {t["team"]: t for t in data["views"]["start"]["table"]}
    changes = {t["team"]: {r: round(100 * (t[r] - start[t["team"]][r]), 1 if r == "winner" else 0) if view == "now" else 0 for r in ROUNDS}
               for t in table}
    favourites = sorted(table, key=lambda t: t["winner"], reverse=True)[:6]
    return render_template("index.html", page="chances", info=info, views=VIEWS, view=view, table=table,
                           rounds=ROUNDS, favourites=favourites, changes=changes,
                           bracket=data["views"][view]["bracket"], start=start)


@app.route("/check")
def check():
    now = data["rounds"][-1]      # the prediction from the start against the table after the last round
    return render_template("check.html", page="check", info=info, rows=data["compared"], summary=now)


@app.route("/results")
def results():
    """The table after a round next to the prediction from before the season."""
    numbers = [str(n) for n in range(info["rounds"], 0, -1)]     # the latest is shown first
    number = int(chosen("round", numbers))
    before_season, then = data["history"][0], data["history"][number]
    teams = [{"team": name, **t, "start": before_season[name],
              "change": round(100 * (t["winner"] - before_season[name]["winner"]), 1)} for name, t in then.items()]
    teams.sort(key=lambda t: t["place"])
    return render_template("results.html", page="results", info=info, rounds=data["rounds"],
                           number=number, teams=teams, matches=data["rounds"][number - 1]["matches"])


@app.route("/teams")
def show_teams():
    games = chosen("games", GAMES)
    return render_template("teams.html", page="teams", info=info, options=GAMES, games=games,
                           teams=data["teams"][games], no_league=set(data["no_league"]))


if __name__ == "__main__":
    app.run(port=5001)
