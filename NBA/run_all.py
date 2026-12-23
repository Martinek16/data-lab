"""Run the whole project: new data -> database -> analysis -> model -> predictions."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

DATA = ["nba-injury/injury_report.py", "nba-database/load_games.py", "nba-database/load_schedule.py",
        "nba-database/load_injuries.py", "nba-database/load_odds.py",
        "nba-database/load_player_odds.py"]
ANALYSIS = ["nba-analysis/analysis.py", "nba-model/game_model.py",
            "nba-model/total_model.py", "nba-model/player_model.py", "nba-model/player_backtest.py"]
PREDICT = ["nba-model/results.py", "nba-model/today.py"]

# "python run_all.py today" skips the analysis and only makes new predictions
steps = DATA + PREDICT if "today" in sys.argv else DATA + ANALYSIS + PREDICT

for script in steps:
    print(f"\n----- {script} -----", flush=True)
    subprocess.run([sys.executable, HERE / script], check=True)
