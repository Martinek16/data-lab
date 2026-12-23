# Champions League prediction

Who will win the Champions League 2026-27? A small website with the chances of all 36 teams.

## How it works

1. **Data**: football results since 2018 from the public ESPN API (European cups and 12 national leagues).
2. **Team strength**: Elo, attack and defence, goals at home and away. All calculated from the results.
3. **Model**: a random forest (scikit-learn) predicts how many goals each team scores in a match.
4. **Simulation**: the rest of the season is played 10,000 times with those goals: league phase, play-off,
   knockout and final. A team's chance = how often it wins.

Injuries and transfers are not included.

## Run

```
pip install -r requirements.txt
python load_matches.py     # download the results
python predict.py          # calculate the predictions
python app.py              # website on http://127.0.0.1:5001
pytest
```
