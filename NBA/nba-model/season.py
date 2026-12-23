"""Who wins the NBA and the NBA Cup? The rest of the season is simulated many times.

Every simulation gives each team a rating (Elo plus a random part, because we do not know
exactly how good a team is), plays all the remaining games, the play-in and the playoffs.
"""
import sqlite3

import numpy as np
import pandas as pd

from features import DB, ELO_HOME, ELO_KEEP, run_elo
from game_model import MARGIN_ERROR, expected_margin

SIMULATIONS = 10000   # in one round
ROUNDS = 10           # 100,000 together, in rounds because all at once needs too much memory
RATING_ERROR = 75    # random part of the rating, see check()
SERIES_HOME = [1, 1, 0, 0, 1, 0, 1]   # the better team plays games 1, 2, 5 and 7 at home


class Simulation:
    def __init__(self, ratings, teams, n=SIMULATIONS, error=RATING_ERROR, seed=1):
        self.rng = np.random.default_rng(seed)
        self.teams = teams
        self.rows = np.arange(n)
        base = np.array([ratings.get(t, 1500.0) for t in teams])
        self.ratings = base + self.rng.normal(0, error, (n, len(teams)))

    def chance(self, home, away, home_court=1.0):
        """Win chance of the home team in every simulation. home, away = numbers of teams."""
        rows = self.rows[:, None] if np.ndim(home) == 1 and len(home) != len(self.rows) else self.rows
        diff = self.ratings[rows, home] - self.ratings[rows, away] + ELO_HOME * home_court
        return 1 / (1 + 10 ** (-diff / 400))

    def game(self, home, away, home_court=1.0):
        """One game in every simulation, returns the winners."""
        return np.where(self.rng.random(len(self.rows)) < self.chance(home, away, home_court), home, away)

    def series_games(self, better, worse):
        """(simulations, 7) True = the better team won. All 7 games are played, the winner is the same."""
        return np.stack([self.game(better, worse, 1 if home else -1) == better for home in SERIES_HOME], axis=1)

    def series(self, better, worse):
        return np.where(self.series_games(better, worse).sum(axis=1) >= 4, better, worse)

    def regular_season(self, games, wins):
        """Number of wins of every team at the end: (simulations, teams)"""
        index = {t: i for i, t in enumerate(self.teams)}
        home, away = games["home_team"].map(index).to_numpy(), games["away_team"].map(index).to_numpy()
        home_won = self.rng.random((len(self.rows), len(games))) < self.chance(home, away)
        one = np.eye(len(self.teams))
        return np.array([wins.get(t, 0) for t in self.teams]) + home_won @ one[home] + ~home_won @ one[away]


def playoffs(sim, wins, conference):
    """Returns {name: table (simulations, teams) of True/False}"""
    n, count = len(sim.rows), len(sim.teams)
    order_value = wins + sim.rng.random(wins.shape) * 0.5   # the same number of wins = random order
    result = {name: np.zeros((n, count), bool) for name in ["top6", "playin", "playoffs", "final", "title"]}
    champions = []
    for name in ["East", "West"]:
        members = np.array([i for i, t in enumerate(sim.teams) if conference[t] == name])
        seeds = members[np.argsort(-order_value[:, members], axis=1)]
        for i in range(10):
            result["top6" if i < 6 else "playin"][sim.rows, seeds[:, i]] = True
        # play-in: the winner of 7-8 is 7th, the loser plays the winner of 9-10 for the 8th place
        seventh = sim.game(seeds[:, 6], seeds[:, 7])
        loser = np.where(seventh == seeds[:, 6], seeds[:, 7], seeds[:, 6])
        eighth = sim.game(loser, sim.game(seeds[:, 8], seeds[:, 9]))
        bracket = [seeds[:, 0], eighth, seeds[:, 3], seeds[:, 4], seeds[:, 1], seventh, seeds[:, 2], seeds[:, 5]]
        for team in bracket:
            result["playoffs"][sim.rows, team] = True
        # home court: the team with the better place before the playoffs
        place = np.full((n, count), 99)
        for i, team in enumerate([seeds[:, k] for k in range(6)] + [seventh, eighth]):
            place[sim.rows, team] = i
        while len(bracket) > 1:
            pairs = zip(bracket[::2], bracket[1::2])
            bracket = [series_by(sim, a, b, -place) for a, b in pairs]
        result["final"][sim.rows, bracket[0]] = True
        champions.append(bracket[0])
    winner = series_by(sim, *champions, order_value)
    result["title"][sim.rows, winner] = True
    return result


def series_by(sim, a, b, value):
    """Series where the team with the higher value has home court."""
    a_better = value[sim.rows, a] >= value[sim.rows, b]
    return sim.series(np.where(a_better, a, b), np.where(a_better, b, a))


def predict_season(ratings, games, wins, conference, seed):
    """Table with one row per team: expected wins and the chances in the playoffs."""
    teams = sorted(conference)
    sim = Simulation(ratings, teams, seed=seed)
    final_wins = sim.regular_season(games, wins)
    result = playoffs(sim, final_wins, conference)
    return pd.DataFrame({"team": teams, "wins": final_wins.mean(axis=0),
                         **{name: table.mean(axis=0) for name, table in result.items()}}).set_index("team")


def predict_games(ratings, games, seed):
    """Chance of the home team in every game that is not played yet."""
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    index = {t: i for i, t in enumerate(teams)}
    sim = Simulation(ratings, teams, seed=seed)
    chance = sim.chance(games["home_team"].map(index).to_numpy(), games["away_team"].map(index).to_numpy())
    return games[["game_date", "home_team", "away_team"]].assign(
        chance=(sim.rng.random(chance.shape) < chance).mean(axis=0)).reset_index(drop=True)


def predict_bracket(ratings, season):
    """The most likely playoffs: places by expected wins, then the better team of every series goes on.

    Returns {"East": [round 1, semifinals, final], "West": ..., "final": series, "playin": {"East": [3 games], ...}}
    """
    teams = list(season.index)
    sim = Simulation(ratings, teams, SIMULATIONS * ROUNDS)
    wins, conference = season["wins"], season["conference"]
    seed = wins.groupby(conference).rank(ascending=False, method="first").astype(int).to_dict()

    def number(team):
        return np.full(len(sim.rows), teams.index(team))

    def match(a, b, chance, score=""):
        """a, b = teams, chance of a. The winner is always the likelier team."""
        return {"teams": [{"team": a, "seed": seed[a], "chance": chance}, {"team": b, "seed": seed[b], "chance": 1 - chance}],
                "winner": a if chance >= 0.5 else b, "score": score}

    def one_game(home, away):
        return match(home, away, float((sim.game(number(home), number(away)) == number(home)).mean()))

    def series(a, b, home_court):
        better, worse = sorted([a, b], key=home_court)
        won = sim.series_games(number(better), number(worse))
        chance = float((won.sum(axis=1) >= 4).mean())
        winner_won = won if chance >= 0.5 else ~won
        # number of games when the winner got the 4th win, the middle value of all simulations
        length = np.argmax(winner_won.cumsum(axis=1) == 4, axis=1)[winner_won.sum(axis=1) >= 4] + 1
        return match(better, worse, chance, f"4-{int(np.median(length)) - 4}")

    result = {"playin": {}}
    champions = []
    for name in ["East", "West"]:
        t = sorted(teams, key=lambda x: (conference[x] != name, seed[x]))[:10]
        first, second = one_game(t[6], t[7]), one_game(t[8], t[9])
        loser = t[7] if first["winner"] == t[6] else t[6]
        third = one_game(loser, second["winner"])
        result["playin"][name] = [first, second, third]
        place = {team: i for i, team in enumerate(t[:6] + [first["winner"], third["winner"]], 1)}
        seed.update(place)
        now = [t[0], third["winner"], t[3], t[4], t[1], first["winner"], t[2], t[5]]
        rounds = []
        while len(now) > 1:
            rounds.append([series(a, b, place.get) for a, b in zip(now[::2], now[1::2])])
            now = [x["winner"] for x in rounds[-1]]
        result[name] = rounds
        champions.append(now[0])
    result["final"] = series(*champions, lambda team: -wins[team])
    return result


def cup_bracket(games, schedule):
    """The knockout games of the cup with the real results and our chance before the game."""
    rows = {"Quarterfinal": [], "Semifinal": [], "Championship": []}
    for word, matches in rows.items():
        for g in schedule[schedule["cup"].str.contains(word, na=False)].itertuples():
            ratings = run_elo(games[games["game_date"] < g.game_date])[1]
            if g.home_team not in ratings or g.away_team not in ratings:
                continue   # not known before the draw
            # semifinals and the final are on a neutral court
            diff = ratings[g.home_team] - ratings[g.away_team] + (ELO_HOME if word == "Quarterfinal" else 0)
            chance = 1 / (1 + 10 ** (-diff / 400))
            played = pd.notna(g.home_pts)
            matches.append({"winner": (g.home_team if g.home_pts > g.away_pts else g.away_team) if played else None,
                            "conference": g.cup.split()[0], "score": "",
                            "teams": [{"team": g.home_team, "chance": chance, "points": int(g.home_pts) if played else None},
                                      {"team": g.away_team, "chance": 1 - chance, "points": int(g.away_pts) if played else None}]})
    result = {"final": rows["Championship"][0] if rows["Championship"] else None}
    for name in ["East", "West"]:
        semifinal = [m for m in rows["Semifinal"] if m["conference"] == name]
        order = [t["team"] for m in semifinal for t in m["teams"]]
        quarter = [m for m in rows["Quarterfinal"] if m["conference"] == name]
        quarter.sort(key=lambda m: order.index(m["winner"]) if m["winner"] in order else 9)
        result[name] = [quarter, semifinal]
    return result


def predict_cup(ratings, schedule, conference, seed):
    """Chances in the NBA Cup from the ratings before its first game, and what really happened."""
    teams = sorted(conference)
    index = {t: i for i, t in enumerate(teams)}
    sim = Simulation(ratings, teams, seed=seed)
    n = len(sim.rows)
    group_games = schedule[schedule["cup"].str.contains("Group", na=False)]
    points = np.zeros((n, len(teams)))   # 1000 for a win + point difference
    groups = {}
    for g in group_games.itertuples():
        home, away = index[g.home_team], index[g.away_team]
        groups.setdefault(g.cup, set()).update([home, away])
        chance = sim.chance(np.full(n, home), np.full(n, away))
        margin = expected_margin(chance) + sim.rng.normal(0, MARGIN_ERROR, n)
        points[:, home] += np.where(margin > 0, 1000, 0) + margin
        points[:, away] += np.where(margin > 0, 0, 1000) - margin

    knockout, title = np.zeros((n, len(teams))), np.zeros((n, len(teams)))
    finalists = []
    for name in ["East", "West"]:
        firsts, seconds = [], []
        for group, members in groups.items():
            if group.startswith(name):
                members = np.array(sorted(members))
                order = members[np.argsort(-points[:, members], axis=1)]
                firsts.append(order[:, 0])
                seconds.append(order[:, 1])

        def best_first(columns):
            table = np.stack(columns, axis=1)
            value = np.take_along_axis(points, table, axis=1)
            return np.take_along_axis(table, np.argsort(-value, axis=1), axis=1)

        firsts, wildcard = best_first(firsts), best_first(seconds)[:, 0]
        for team in [firsts[:, 0], firsts[:, 1], firsts[:, 2], wildcard]:
            knockout[sim.rows, team] = 1
        a = sim.game(firsts[:, 0], wildcard)
        b = sim.game(firsts[:, 1], firsts[:, 2])
        finalists.append(sim.game(a, b, 0))   # semifinals and the final are on a neutral court
    title[sim.rows, sim.game(*finalists, 0)] = 1

    # what really happened: the last round of every team
    real = dict.fromkeys(teams, "Group")
    for word, text in [("Quarterfinal", "Quarterfinal"), ("Semifinal", "Semifinal"), ("Championship", "Final")]:
        for g in schedule[schedule["cup"].str.contains(word, na=False)].itertuples():
            for t in (g.home_team, g.away_team):
                if t in real:   # before the draw the teams are not known
                    real[t] = text
            if word == "Championship" and pd.notna(g.home_pts):
                real[g.home_team if g.home_pts > g.away_pts else g.away_team] = "Winner"
    group_of = {teams[i]: group for group, members in groups.items() for i in members}
    return pd.DataFrame({"team": teams, "group": [group_of.get(t) for t in teams],
                         "knockout": knockout.mean(axis=0), "title": title.mean(axis=0),
                         "real": [real[t] for t in teams]}).set_index("team")


def count_wins(games):
    winners = games["home_team"].where(games["home_pts"] > games["away_pts"], games["away_team"])
    return winners.value_counts().to_dict()


def read_season():
    con = sqlite3.connect(DB, timeout=60)
    games = pd.read_sql("SELECT * FROM games ORDER BY game_date, game_id", con)
    schedule = pd.read_sql("SELECT * FROM schedule ORDER BY game_date, game_id", con)
    conference = dict(con.execute("SELECT abbr, conference FROM teams"))
    con.close()
    return games, schedule, conference


def predict_all():
    """Everything for the page Predictions"""
    games, schedule, conference = read_season()
    season = games["season"].max()
    now = games[games["season"] == season]
    regular = schedule[schedule["game_id"].str.startswith("002")]
    rest = regular[~regular["game_id"].isin(now["game_id"])]
    ratings = run_elo(games)[1]
    old = run_elo(games[games["season"] != season])[1]
    start = {t: 1500 + ELO_KEEP * (r - 1500) for t, r in old.items()}   # same as a new season in run_elo
    first_cup_day = schedule[schedule["cup"].notna()]["game_date"].min()
    before_cup = run_elo(games[games["game_date"] < first_cup_day])[1]

    def average(predict, *args):
        tables = [predict(*args, seed=seed) for seed in range(ROUNDS)]
        result = tables[0].copy()
        for column in result.select_dtypes("number"):
            result[column] = sum(t[column] for t in tables) / ROUNDS
        return result

    table = average(predict_season, ratings, rest, count_wins(now), conference)
    return {"season": table, "season_start": average(predict_season, start, regular, {}, conference),
            "bracket": predict_bracket(ratings, table.assign(conference=pd.Series(conference))),
            "next_games": average(predict_games, ratings, rest[["game_date", "home_team", "away_team"]]),
            "cup": average(predict_cup, before_cup, schedule, conference),
            "cup_bracket": cup_bracket(games, schedule)}


def check():
    """Test on past seasons: predict the final number of wins from the games until December 23."""
    games, _, conference = read_season()
    teams = sorted(conference)
    for error in [0, 50, 75, 100]:
        misses, simple, inside = [], [], []
        for season in ["2023-24", "2024-25", "2025-26"]:
            day = f"{season[:4]}-12-23"
            this = games[games["season"] == season]
            before, after = this[this["game_date"] < day], this[this["game_date"] >= day]
            sim = Simulation(run_elo(games[games["game_date"] < day])[1], teams, 2000, error)
            wins = count_wins(before)
            final = sim.regular_season(after, wins)
            real = np.array([count_wins(this).get(t, 0) for t in teams])
            played = pd.concat([before["home_team"], before["away_team"]]).value_counts()
            simple += [abs(wins.get(t, 0) / played[t] * 82 - r) for t, r in zip(teams, real)]
            misses += list(abs(final.mean(axis=0) - real))
            low, high = np.percentile(final, [10, 90], axis=0)
            inside += list((real >= low) & (real <= high))
        print(f"rating error {error:>3}: wrong by {np.mean(misses):.1f} wins (same win % as now: "
              f"{np.mean(simple):.1f}), real wins inside the 80 % interval {np.mean(inside):.0%}")


if __name__ == "__main__":
    check()
    data = predict_all()
    cup = data["cup"]
    print(data["season"].assign(title_before=data["season_start"]["title"]).sort_values("title", ascending=False).head(10).round(2))
    print(cup.sort_values("title", ascending=False).head(10).round(2))
