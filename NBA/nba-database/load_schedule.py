"""Load the schedule of this season (also the NBA Cup games) into nba.db."""
import sqlite3

from nba_api.stats.endpoints import scheduleleaguev2

from load_games import CURRENT_SEASON, DB, HERE, save


def main():
    df = scheduleleaguev2.ScheduleLeagueV2(season=CURRENT_SEASON, timeout=60).get_data_frames()[0]
    df = df[df["gameId"].str[:3].isin(["002", "006"])]   # regular season and the cup final
    finished = df["gameStatus"] == 3
    is_cup = df["gameLabel"].fillna("").str.contains("NBA Cup")
    table = df[["gameId"]].rename(columns={"gameId": "game_id"})
    table["game_date"] = df["gameDateEst"].str[:10]
    table["home_team"], table["away_team"] = df["homeTeam_teamTricode"], df["awayTeam_teamTricode"]
    table["home_pts"] = df["homeTeam_score"].where(finished)
    table["away_pts"] = df["awayTeam_score"].where(finished)
    table["cup"] = df["gameSubLabel"].where(is_cup)

    con = sqlite3.connect(DB, timeout=60)
    con.executescript((HERE / "schema.sql").read_text())
    con.execute("DELETE FROM schedule")   # games can be moved to another day
    save(con, "schedule", table)
    con.commit()
    con.close()
    print(f"schedule: {len(table)} games, {(~finished).sum()} not played yet")


if __name__ == "__main__":
    main()
