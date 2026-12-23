"""Bets on games (winner, spread, total), each with the reasons for it and against it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nba-players"))
from with_without import MIN_GAMES, find_player, split_games, team_results, team_with_without


def head_to_head(teams, team, opp):
    """Last 10 games between two teams, also from past seasons."""
    return teams[(teams["team"] == team) & (teams["opp"] == opp)].dropna(subset=["margin"]).tail(10)


def line_results(games, odds, team):
    """Games of the team this season against the bookmaker lines.

    beat_spread and beat_total are in points: above 0 = covered the handicap / went over.
    """
    df = team_results(games, team).merge(odds[["game_id", "spread", "total"]], on="game_id", how="left")
    own_spread = df["spread"].where(df["where"] == "home", -df["spread"])
    df["points"] = df["scored"] + df["allowed"]
    df["beat_spread"] = df["margin"] + own_spread
    df["beat_total"] = df["points"] - df["total"]
    return df


def count_wins(values):
    """(won, played), a result exactly on the line does not count"""
    return int((values > 0).sum()), int((values.notna() & (values != 0)).sum())


def record(results):
    wins = int((results["margin"] > 0).sum())
    return f"{wins}-{len(results) - wins}"


def missing_reason(games, box, team, name):
    """Who is out and what usually happens to the team without him."""
    found = find_player(box, name)
    text = f"{team} plays without {name}"
    if found is None:
        return text
    player_id = found[0]
    text += f" ({box[box['player_id'] == player_id]['pts'].mean():.0f} points per game)"
    split = split_games(games, box, player_id, team)
    table = team_with_without(split)
    if len(table) == 2 and table["games"].min() >= MIN_GAMES:
        without, with_him = table.loc["without him"], table.loc["with him"]
        text += f", without him they are {record(split[~split['played']])}"
        if without["allowed"] - with_him["allowed"] >= 3:
            text += f" and allow {without['allowed'] - with_him['allowed']:.0f} more points"
        if with_him["scored"] - without["scored"] >= 3:
            text += f" and score {with_him['scored'] - without['scored']:.0f} points less"
        if without["margin"] >= with_him["margin"]:
            text += ", but they are not worse without him"
    return text


def side_facts(games, box, teams, game_id, team):
    """Everything good and bad about one team before this game."""
    row = teams[(teams["game_id"] == game_id) & (teams["team"] == team)].iloc[0]
    results = teams[(teams["team"] == team) & (teams["season"] == row["season"])].dropna(subset=["margin"])
    good, bad = [], []

    last10 = results.tail(10)
    form = (f"{team} is {record(last10)} in the last 10 games "
            f"({last10['margin'].mean():+.1f} points per game)")
    if last10["margin"].mean() > 1:
        good.append(form)
    elif last10["margin"].mean() < -1:
        bad.append(form)

    place = results[results["is_home"] == row["is_home"]]
    wins = (place["margin"] > 0).mean()
    text = f"{team} is {record(place)} {'at home' if row['is_home'] else 'away'} this season"
    if wins >= 0.55:
        good.append(text)
    elif wins <= 0.45:
        bad.append(text)

    # attack and defense compared with the other teams, only if it is top 10 or bottom 10
    season = teams[teams["season"] == row["season"]].dropna(subset=["margin"])
    averages = (season.rename(columns={"pts": "scored", "opp_pts": "allowed"})
                .groupby("team")[["scored", "allowed"]].mean())
    for column, name, best_first in [("scored", "attack", False), ("allowed", "defense", True)]:
        place = int(averages[column].rank(ascending=best_first)[team])
        text = f"{team} {name} is ranked {place} of 30 ({averages.loc[team, column]:.1f} points {column})"
        if place <= 10:
            good.append(text)
        elif place > 20:
            bad.append(text)

    meetings = head_to_head(teams, team, row["opp"])
    wins = int((meetings["margin"] > 0).sum())
    if len(meetings) >= 5 and wins / len(meetings) >= 0.6:
        good.append(f"{team} won {wins} of the last {len(meetings)} games against {row['opp']}")

    if row["rest"] == 1:
        bad.append(f"{team} also played yesterday")
    bad += [missing_reason(games, box, team, n) for n in row["missing_names"]]
    return good, bad


def spread_facts(g, p, line, teams, results):
    """List of (text, True if it speaks for the home team). line = for the home team"""
    margin = p["margin"]
    facts = [(f"we expect {g.home_team if margin > 0 else g.away_team} to win by {abs(margin):.1f}", margin + line > 0)]
    for team, df in results.items():
        own_line = line if team == g.home_team else -line
        won, played = count_wins(df["margin"] + own_line)
        facts.append((f"{team} would cover {own_line:+.1f} in {won} of {played} games this season",
                      (won / played > 0.5) == (team == g.home_team)))
    meetings = head_to_head(teams, g.home_team, g.away_team)
    if len(meetings) >= 5:
        average = meetings["margin"].mean()
        facts.append((f"{g.home_team if average > 0 else g.away_team} was better by {abs(average):.1f} "
                      f"points on average in the last {len(meetings)} games between them", average + line > 0))
    return facts


def total_facts(g, p, line, teams, results):
    """List of (text, True if it speaks for over)"""
    facts = [(f"we expect {p['total']:.1f} points", p["total"] > line)]
    for team, df in results.items():
        won, played = count_wins(df["points"] - line)
        facts.append((f"{team} games had more than {line} points in {won} of {played}, average {df['points'].mean():.1f}, "
                      f"last 10 {df['points'].tail(10).mean():.1f}", df["points"].mean() > line))
    meetings = head_to_head(teams, g.home_team, g.away_team)
    if len(meetings) >= 5:
        average = (meetings["pts"] + meetings["opp_pts"]).mean()
        facts.append((f"the last {len(meetings)} games between them had {average:.1f} points on average",
                      average > line))
    return facts


def game_bets(g, teams, games, box, odds, p):
    """Pairs of bets for one game: winner, spread and total. Every side has its own line and reasons.

    p = result of predict_game in simulation.py. The odds are ours: 1 / chance. "pick" = our choice.
    "offer" = what the bookmaker pays for the same bet, only if he offers it.
    """
    def bet(kind, side, team, text, line, chance, facts, offer=None):
        first = side in ("home", "over")
        return {"id": f"{g.home_team}{kind}-{side}", "type": kind, "side": side, "line": line,
                "game": f"{g.away_team} @ {g.home_team}", "team": team, "text": text, "model": chance,
                "odds": 1 / max(chance, 0.01), "offer": offer if offer == offer else None,   # NaN = no offer
                "pick": side in (p["winner"], p["total_side"]),
                "for": [t for t, speaks_for_first in facts if speaks_for_first == first],
                "against": [t for t, speaks_for_first in facts if speaks_for_first != first]}

    home_good, home_bad = side_facts(games, box, teams, g.game_id, g.home_team)
    away_good, away_bad = side_facts(games, box, teams, g.game_id, g.away_team)
    facts = [(t, True) for t in home_good + away_bad] + [(t, False) for t in away_good + home_bad]
    results = {t: line_results(games, odds, t) for t in (g.home_team, g.away_team)}
    winners, spreads, totals = [], [], []
    for side, team, chance, offer in [("home", g.home_team, p["win"], g.home_odds),
                                      ("away", g.away_team, 1 - p["win"], g.away_odds)]:
        winners.append(bet("winner", side, team, f"{team} wins", None, chance, facts, offer))
        line, chance = p[side + "_line"]
        spreads.append(bet("handicap", side, team, f"{team} {line:+.1f}", line, chance,
                           spread_facts(g, p, line if side == "home" else -line, teams, results)))
    for side in ("over", "under"):
        line, chance = p[side + "_line"]
        totals.append(bet("total", side, None, f"{side.capitalize()} {line}", line, chance,
                          total_facts(g, p, line, teams, results)))
    return [winners, spreads, totals]
