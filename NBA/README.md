# NBA

Small NBA data projects that share one SQL database. The main one is **`nba-app`**, a website that shows the results of
all the others: today's games, player bets with reasons, a ticket generator, teams, players, a playoff bracket and how
often our old predictions were right.

## Projects

| Folder | What it does |
|---|---|
| **`nba-app`** | **the main project: website (Flask, HTML, CSS, JavaScript)** |
| `nba-injury` | downloads the official injury report (PDF) and turns it into a table |
| `nba-database` | loads games, player stats, odds and injuries into SQLite |
| `nba-analysis` | SQL analysis: home court, days off, bookmaker odds |
| `nba-players` | how a team or a teammate plays with and without a player |
| `nba-model` | predicts games and players, simulates the season, checks old predictions |
| `nba-data` | list of teams |

How they work together: **NBA stats, injury report, odds → SQL database → analysis and models → website**

## Run

```
pip install -r requirements.txt
python nba-app/app.py
```

Then open http://127.0.0.1:5000. The first start downloads five seasons and takes about 20 minutes. Later the website
updates itself in the background.

The smaller projects also work alone (after the first start):

```
python nba-players/with_without.py "Austin Reaves" --without "Luka Doncic"
python nba-model/predict_player.py "Austin Reaves" --line 20.5
python nba-analysis/analysis.py
pytest nba-model
```

## How the predictions work

1. **Winner:** logistic regression with team strength (Elo), form, rest and missing players.
2. **Total points:** linear regression with the last 10 games of both teams.
3. **Players:** gradient boosting for points, rebounds and assists.
4. **Simulation:** every game is played 100,000 times. This gives the chances for the winner, spread and total, and also
   for the playoffs and the champion.

The models learn from past seasons and are tested on later ones. They use only data from before each game.

## Results

Season 2026-27 until December 22, 359 games:

| Our pick | Bets | We said | Right |
|---|---|---|---|
| winner | 359 | 67 % | 65 % |
| spread | 359 | 71 % | 66 % |
| total points | 359 | 71 % | 69 % |
| player points | 244 | 73 % | 78 % |
| player rebounds | 594 | 78 % | 80 % |
| player assists | 468 | 80 % | 84 % |

**The model does not beat the bookmaker.** For the winner it was right in 64.6 % of the games and the bookmaker in 65.2 %.
The same stake on every winner lost 6.5 %. Our spreads, totals and player bets are easier lines with lower odds, so many
right bets do not mean profit.

## Limits

- All these picks were calculated later, when it was already known who did not play. I also chose the rules after
  looking at these games, so only new games are a real test.
- Games without a player are often only 5 or 10, so the difference can be luck.
- The season simulation does not include injuries.
- The odds come from a public ESPN API that is not documented and can change.
