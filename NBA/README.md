# NBA project

Several small projects that share one SQL database. Together they answer questions like:

- How many points does Austin Reaves score when Luka Dončić does not play?
- How much is a player worth to his team?
- What is the chance that the Lakers win today, and what if a player is out?
- Which games would I put on a ticket today, and why?

## Parts

| Folder | What it does |
|---|---|
| `nba-data` | list of teams (arena, time zone, conference) |
| `nba-injury` | downloads the official injury report (PDF) and saves it as CSV |
| `nba-database` | SQLite database: games, schedule, team stats, player box scores by quarter, player info, odds, injuries, our picks |
| `nba-analysis` | SQL analysis: home court, days off, bookmaker margin, odds movement |
| `nba-players` | every player: team and teammates with him and without him |
| `nba-model` | win model, player model (points, rebounds, assists), season simulation, bets with reasons, results of our picks |
| `nba-app` | website (Flask, HTML, CSS, JavaScript): today's games with odds, ticket, teams, players, predictions, results |

Data: `nba_api` (stats.nba.com), NBA injury report, public ESPN API for odds.

## How to run

```
pip install -r requirements.txt
python nba-app/app.py      # website on http://127.0.0.1:5000, downloads new data by itself
python run_all.py          # everything again, also the analysis and the tests of the models
```

The first start downloads five seasons and takes about 20 minutes. After that the website shows the saved data at once and gets new data in the background (about two minutes): every time it
is started, and when somebody opens a page and the data are older than 30 minutes. Then the page loads again.

Some parts can be used alone:

```
python nba-players/with_without.py "Austin Reaves" --without "Luka Doncic"
python nba-model/predict_player.py "Austin Reaves" --period 1 --line 6.5
python nba-model/predict_games.py
pytest nba-model
```

## How it works

**Win model.** Logistic regression with four differences between the teams: Elo rating, average
margin in the last 10 games, days of rest, and points per game of the regular players who are missing.

**Player points, rebounds and assists.** Gradient boosting predicts the average from his last games, minutes, rest, what
the opponent allows and what the missing teammates usually do. For "over 24.5" I look at 1000 past games with
a similar prediction and count how often the player scored more.

**Simulation.** Every game is played 100,000 times with our expected margin and total (`simulation.py`). The
score, winner, spread and total come from the same simulations, so they cannot tell different stories.
The bookmaker is not used in our chances.

**Our bets.** Instead of 50:50 bets I look for the hardest line that we still give at least 70 %:

- spread and total: every side has its own best line. Green is our choice: the team that we think will win, and
  over if we expect more points than in an average game, else under
- players: over a number of points, rebounds or assists. He also had to do it in 80 % of his games this season and
  in 8 of the last 10. The best 5 for each game are shown.

**Reasons for players** (`player_reasons` in `player_bets.py`): what he does without the teammate who is out, how many
points, rebounds or assists the opponent allows, who is missing there, minutes and form in the last 5 games, earlier games
against this team, speed of the game, rest and a possible easy win. A bet is shown only if at least one of them
speaks for it and not more against it. This last filter was not tested on past games.

**Our odds** are 1 / chance (70 % is 1.43). A bet makes sense only if a bookmaker pays more.

**Ticket.** You choose the total odds and the kinds of bets. Your own picks stay and the page adds others from our best
bets, at most one per game. High total odds come from more picks, not from likely losers. Whole tickets were not
backtested, only single bets.

**Champion and cup.** `season.py` plays the rest of the season, the play-in and the playoffs 100,000 times from
the Elo ratings. The bracket shows the likelier winner of every series (also 100,000 times), and there is a chance for every
remaining game. Every simulation changes the ratings a little, because we do not know exactly how good a team is.
Injuries are not included. Tested on three past seasons from December 23: the final number of wins was wrong by
4.6 on average (5.0 if every team keeps its win percentage), and 81 % of teams were inside the 80 % interval.
The size of the random part was chosen on the same three seasons. The champion prediction itself was not tested.

**Results.** `today.py` saves our picks before the games: winner, spread, total and up to 5 player bets.
If it did not run on some day, `results.py` calculates the picks later with models from past seasons only. Then
we already know who did not play, so those picks can look a little too good. The page shows both kinds together.

`nba-model/today.py` prepares everything for the website and saves it to `nba-app/today.pkl`, so the pages only
read data.

**Only data from before the game** is used for every feature, and the test seasons are later than the
training seasons. `test_features.py` checks this for the game features.

The website and the analysis use only the 2026-27 season. The models learn from 2022-23 to 2024-25 too,
because one season was not enough: trained only on this season, the player model was worse than guessing 50 %.

## Results

Trained on 2022-23 to 2024-25. Lower Brier score is better.

| Winner of the game | 2025-26 accuracy | 2025-26 Brier | 2026-27 accuracy | 2026-27 Brier |
|---|---|---|---|---|
| only Elo | 69.2 % | 0.204 | 64.1 % | 0.225 |
| my model | 69.7 % | 0.199 | 64.6 % | 0.225 |
| bookmaker | 69.6 % | 0.194 | 65.2 % | 0.213 |

(1151 and 359 games, 2026-27 until December 22)

**The model does not beat the bookmaker.** One unit on every game where the model saw value lost 11 % in
2025-26 and 19 % in 2026-27. The ticket rule (model and bookmaker both at least 60 %) won 78 % and 71 % of
the bets, but still lost 2.5 % and 8 %, because the odds are low and include a margin of about 4.4 %.

Player points, both test seasons (23,874 rows):

| | average error, last-10 average | average error, model |
|---|---|---|
| whole game | 5.01 | 4.90 |
| first quarter | 2.25 | 2.20 |

Against real bookmaker lines (4,606 lines, October 31 to December 22, model trained on past seasons):

| | model | bookmaker |
|---|---|---|
| player points, average error | 5.00 | 4.86 |
| player points, Brier | 0.260 | 0.249 |
| total points of the game, average error 2026-27 | 14.8 | 14.0 |

The same test for all lines, betting on the side the model prefers:

| | lines | model Brier | bookmaker Brier | right | profit |
|---|---|---|---|---|---|
| points | 4,606 | 0.259 | 0.249 | 49.8 % | -6.9 % |
| rebounds | 4,337 | 0.256 | 0.246 | 52.2 % | -6.3 % |
| assists | 3,591 | 0.255 | 0.245 | 53.2 % | -6.2 % |

(This table is from before the model knew the rebounds and assists of missing teammates and of the opponent. With them
Brier is 0.255 and 0.254.)

Our bets in 2026-27 until December 22 (359 games), the models learned only from past seasons:

| | bets | we said | right |
|---|---|---|---|
| winner | 359 | 67 % | 65 % |
| our spread | 359 | 71 % | 66 % |
| our total | 359 | 71 % | 69 % |
| player points | 244 | 73 % | 78 % |
| player rebounds | 594 | 78 % | 80 % |
| player assists | 468 | 80 % | 84 % |

The rule for players also worked in 2025-26 (6,610 bets, said 73-79 %, right 74-79 %). I chose the rules after looking at
these seasons, so new games are the real test. **More right bets does not mean profit**: easier lines have lower
odds. Old odds for these lines are not saved, so the profit is not known. The same stake on every winner lost 6.5 %.

Without a safer line: for total points the model picked the right
side in 49 % of the games, for the handicap in 50.5 % (2025-26) and 44.6 % (2026-27), and about 52.4 % is needed
for profit. The bookmaker is better here too.

Without the bookmaker lines the probabilities are close to reality: when the model says about 64 % for the first quarter, it happens 62 % of the time.

## Problems I found

- A negative binomial distribution was wrong for quarters (it said 65 %, it happened 52 %), because
  points come in twos and threes. I replaced it with counting similar games. I chose this after looking
  at the test seasons, so the result can be a little optimistic.
- First I thought there were no free odds for player points, then I found them in the ESPN API.
  The answer does not say which price is over. The first one is: when it is lower, over happens more often.
- ESPN had swapped opening odds for SAS-DAL on 2026-11-04. It looked like a huge odds movement.
- The NBA does not publish old injury reports as data. For past games a player counts as missing if he
  played recently but is not in the box score. This can also be a coach decision.

## Limits

- Games with and without a player are often only 5 or 10. That can be luck, and other injuries
  and opponents are not taken into account.
- The bookmaker lines for players are only from this season.
- Only regular season games. The ESPN API is not documented and can change.

Next: play-by-play data and a model of expected minutes.
