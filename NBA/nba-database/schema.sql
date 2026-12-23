-- One database for the whole project. Every other script reads from here.

CREATE TABLE IF NOT EXISTS teams (
    team_id    INTEGER PRIMARY KEY,
    abbr       TEXT UNIQUE NOT NULL,
    name       TEXT,
    city       TEXT,
    conference TEXT,
    division   TEXT,
    arena      TEXT,
    timezone   TEXT
);

CREATE TABLE IF NOT EXISTS games (
    game_id   TEXT PRIMARY KEY,
    season    TEXT NOT NULL,
    game_date TEXT NOT NULL,
    home_team TEXT NOT NULL REFERENCES teams(abbr),
    away_team TEXT NOT NULL REFERENCES teams(abbr),
    home_pts  INTEGER,
    away_pts  INTEGER
);

CREATE TABLE IF NOT EXISTS team_stats (
    game_id TEXT REFERENCES games(game_id),
    team    TEXT REFERENCES teams(abbr),
    pts INTEGER, fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER,
    ftm INTEGER, fta INTEGER, oreb INTEGER, dreb INTEGER,
    ast INTEGER, stl INTEGER, blk INTEGER, tov INTEGER, pf INTEGER,
    PRIMARY KEY (game_id, team)
);

-- period 0 = whole game, 1-4 = quarters
CREATE TABLE IF NOT EXISTS player_stats (
    game_id     TEXT REFERENCES games(game_id),
    player_id   INTEGER,
    player_name TEXT,
    team        TEXT REFERENCES teams(abbr),
    period      INTEGER,
    min REAL, pts INTEGER,
    fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER, ftm INTEGER, fta INTEGER,
    oreb INTEGER, dreb INTEGER, reb INTEGER, ast INTEGER, stl INTEGER, blk INTEGER,
    tov INTEGER, pf INTEGER, plus_minus INTEGER,
    PRIMARY KEY (game_id, player_id, period)
);

-- players of this season
CREATE TABLE IF NOT EXISTS players (
    player_id INTEGER PRIMARY KEY,
    position  TEXT,     -- G, F, C or a mix like G-F
    height    TEXT,
    weight    TEXT,
    jersey    TEXT,
    country   TEXT
);

-- decimal odds; spread is for the home team (-5.5 = home is favourite)
CREATE TABLE IF NOT EXISTS odds (
    game_id    TEXT PRIMARY KEY REFERENCES games(game_id),
    provider   TEXT,
    home_open  REAL, away_open  REAL,
    home_close REAL, away_close REAL,
    spread     REAL,
    total      REAL
);

-- games that have not started yet (rewritten on every run)
CREATE TABLE IF NOT EXISTS upcoming (
    game_date  TEXT,
    home_team  TEXT,
    away_team  TEXT,
    start_utc  TEXT,
    home_odds  REAL,
    away_odds  REAL,
    spread     REAL,     -- for the home team
    total      REAL,     -- over/under line
    over_odds  REAL,
    under_odds REAL,
    home_spread_odds REAL,
    away_spread_odds REAL,
    PRIMARY KEY (game_date, home_team, away_team)
);

-- bookmaker lines for points, rebounds and assists of a player
CREATE TABLE IF NOT EXISTS player_lines (
    game_date  TEXT,
    home_team  TEXT,
    player     TEXT,
    stat       TEXT,     -- pts, reb or ast
    line       REAL,
    over_odds  REAL,
    under_odds REAL,
    PRIMARY KEY (game_date, player, stat)
);

-- other lines for today, only over: "30+ points" is saved as 29.5
CREATE TABLE IF NOT EXISTS other_lines (
    player     TEXT,
    stat       TEXT,
    line       REAL,
    over_odds  REAL,
    PRIMARY KEY (player, stat, line)
);

-- ESPN has its own player ids
CREATE TABLE IF NOT EXISTS espn_players (
    espn_id INTEGER PRIMARY KEY,
    name    TEXT
);

-- what the model said before the game, so it can be checked later
CREATE TABLE IF NOT EXISTS predictions (
    game_date TEXT,
    home_team TEXT,
    away_team TEXT,
    created   TEXT,
    home_prob REAL,
    home_odds REAL,
    away_odds REAL,
    PRIMARY KEY (game_date, home_team, away_team)
);

-- history of injury reports, a new report never overwrites an old one
CREATE TABLE IF NOT EXISTS injuries (
    report TEXT,
    team   TEXT,
    player TEXT,
    status TEXT,
    reason TEXT,
    PRIMARY KEY (report, team, player)
);

CREATE INDEX IF NOT EXISTS idx_games_date ON games(game_date);
CREATE INDEX IF NOT EXISTS idx_player ON player_stats(player_id, period);

-- all games of this season, also the ones not played yet
CREATE TABLE IF NOT EXISTS schedule (
    game_id    TEXT PRIMARY KEY,
    game_date  TEXT,
    home_team  TEXT,
    away_team  TEXT,
    home_pts   INTEGER,
    away_pts   INTEGER,
    cup        TEXT      -- "East Group A", "West Semifinal", "Championship" or empty
);

-- our picks for every game: winner, spread, total and the top 5 player bets
CREATE TABLE IF NOT EXISTS picks (
    game_date  TEXT,
    home_team  TEXT,
    away_team  TEXT,
    kind       TEXT,     -- winner, handicap, total, pts, reb, ast
    player_id  INTEGER,  -- 0 for bets on the game
    name       TEXT,     -- "LAL", "Over" or name of the player
    side       TEXT,     -- home, away, over, under
    line       REAL,
    odds       REAL,     -- of the bookmaker, empty if he does not offer this bet or we do not know
    model      REAL,     -- our chance
    saved      TEXT,     -- "before" the game or calculated "after" it with a model from past seasons
    PRIMARY KEY (game_date, home_team, kind, player_id)
);
