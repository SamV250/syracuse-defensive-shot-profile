"""Project-wide constants. Every number that defines the dataset or an analysis choice lives here."""
from pathlib import Path

# ---- data definition -------------------------------------------------------------------------
DATA_CUTOFF = "2026-11-26"          # inclusive, UTC date. Games after this are ignored.
SEASONS = (2026, 2027)              # ESPN season = ending year: 2026 -> 2025-26, 2027 -> 2026-27
SEASON_LABEL = {2026: "2025-26", 2027: "2026-27"}
SYRACUSE_ID = "183"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"

ACC = {
    "103": "Boston College", "25": "California", "228": "Clemson", "150": "Duke",
    "52": "Florida State", "59": "Georgia Tech", "97": "Louisville", "2390": "Miami",
    "152": "NC State", "153": "North Carolina", "87": "Notre Dame", "221": "Pittsburgh",
    "2567": "SMU", "24": "Stanford", "183": "Syracuse", "258": "Virginia",
    "259": "Virginia Tech", "154": "Wake Forest",
}

# ---- paths ------------------------------------------------------------------------------------
DATA = Path("data")
CACHE = DATA / "cache"              # slimmed ESPN game summaries (not committed)
PROCESSED = DATA / "processed"      # shots.parquet, games.parquet (not committed)
OUT = Path("outputs")
DOCS = Path("docs")

# ---- data-quality policy ------------------------------------------------------------------------
MIN_GAME_COORD_COVERAGE = 0.95      # a game is used for location analysis only if >=95% of FGA have x,y
# Venue coordinate-validity gate. Discovered in the release audit: at ONE venue (Syracuse's home arena) ESPN's
# shot coordinates are not comparable to the other 188 venues (no corner-three locations; rim attempts spread outward).
# Geometry-free test: raw corner zone = three-point attempt with y <= 5 and |x - 25| >= 20.
RAW_CORNER_Y_MAX = 5.0
RAW_CORNER_X_MIN = 20.0
VENUE_MIN_GAMES = 5                 # venue needs this many games with >= VENUE_MIN_3PA three-point attempts
VENUE_MIN_3PA = 10
VENUE_MIN_CORNER_SHARE = 0.05       # venue mean raw-corner share of 3PA below this => coordinates not comparable
FG_TYPES = ("JumpShot", "LayUpShot", "DunkShot", "TipShot")
FT_TYPES = ("MadeFreeThrow",)       # ESPN labels missed free throws with this type too

# ---- geometry (real-world constants; the court->coordinate scale is FITTED, see geometry.py) ----
FT_ARC_RADIUS = 22.146              # NCAA men's 3-pt arc, feet from hoop centre (22' 1 3/4")
FT_CORNER_X = 21.667                # NCAA men's corner 3-pt line, feet from hoop centre (21' 8")
FT_HOOP_FROM_BASELINE = 5.25
RIM_RADIUS_FT = 4.0                 # restricted-area arc
SHORT_TWO_RADIUS_FT = 10.0          # outer edge of "short non-rim two" band (radial, not the lane)

# ---- modelling / analysis choices (fixed in advance, never tuned on the backtest) ----------------
RANDOM_SEED = 20261126
N_BOOT = 3000
SHOOTER_PRIOR_ATTEMPTS = 60         # empirical-Bayes strength for shooter make-rate
REGION_PPS_PRIOR = 30               # shrinkage (shots) of a team's regional PPS toward league
REGION_MIX_PRIOR = 50               # shrinkage (shots) of a team's regional shot mix toward league
MIN_BASELINE_SHOTS = 150            # opponent team-season needs this many non-Syracuse FGA as own control
MIN_BASELINE_SENSITIVITY = (50, 100, 150, 250, 400)
BACKTEST_MIN_PRIOR_SYR_GAMES = 8
BACKTEST_MIN_OPP_PRIOR_FGA = 100

# Coordinate-free shot categories (valid at every venue; used for the headline analysis and the scouting projection)
CATS = ["three", "close_type", "jumper2"]
CAT_LABEL = {"three": "Three-point attempt", "close_type": "Layup / dunk / tip", "jumper2": "Two-point jump shot"}

REGIONS = ["rim", "short_two", "long_two", "corner3", "above_break3"]
REGION_LABEL = {"rim": "Rim (<=4 ft)", "short_two": "Short non-rim 2 (4-10 ft)",
                "long_two": "Long 2 (>10 ft)", "corner3": "Corner 3", "above_break3": "Above-break 3"}
