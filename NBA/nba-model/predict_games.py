"""Predict today's games, compare with the odds and save the predictions."""
import sqlite3
from datetime import datetime

from features import DB, GAME_FEATURES, add_upcoming, build_games, read_db
from game_model import MIN_EDGE, fair_prob, train_model


def predict_today(games, players, upcoming, injuries):
    """Returns (today's games with probabilities, team table, model)."""
    df, teams = build_games(add_upcoming(games, upcoming), players, injuries)
    is_new = df["game_id"].str.startswith("next_")
    model = train_model(df[~is_new])   # for real predictions use all finished games
    today = df[is_new].merge(upcoming, on=["game_date", "home_team", "away_team"])
    today[["home_odds", "away_odds"]] = today[["home_odds", "away_odds"]].astype(float)
    if today.empty:
        return today, teams, model
    today["prob"] = model.predict_proba(today[GAME_FEATURES])[:, 1]
    today["market"] = fair_prob(today["home_odds"], today["away_odds"])
    return today, teams, model


def save_predictions(today):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = [(g.game_date, g.home_team, g.away_team, now, g.prob,
             None if g.home_odds != g.home_odds else g.home_odds,    # NaN -> NULL
             None if g.away_odds != g.away_odds else g.away_odds) for g in today.itertuples()]
    con = sqlite3.connect(DB, timeout=60)
    con.executemany("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def main():
    games, players, _, upcoming, injuries = read_db()
    if upcoming.empty:
        print("No upcoming games. Run nba-database/load_odds.py first.")
        return
    today, _, _ = predict_today(games, players, upcoming, injuries)
    save_predictions(today)

    print(f"Date: {today['game_date'].iloc[0]}, injury report: {injuries['report'].max()}")
    print("game        model  market  home odds  away odds  value")
    for g in today.itertuples():
        edges = {g.home_team: g.prob * g.home_odds - 1, g.away_team: (1 - g.prob) * g.away_odds - 1}
        team = max(edges, key=edges.get)
        value = f"{team} {edges[team]:+.0%}" if edges[team] > MIN_EDGE else ""
        print(f"{g.away_team} @ {g.home_team}   {g.prob:4.0%}   {g.market:5.0%}"
              f"  {g.home_odds:>9}  {g.away_odds:>9}  {value}")
    print("\n'value' = profit the model expects. In the backtest these bets LOST money,")
    print("so a big number usually means the bookmaker knows something the model does not.")


if __name__ == "__main__":
    main()
