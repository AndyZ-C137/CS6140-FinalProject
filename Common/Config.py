# Common/Config.py
LMB: float = 10.0
RATING_MIN: float = 0.5
RATING_MAX: float = 5.0

K_ITEM: int = 20          # number of item neighbors
MIN_OVERLAP_ITEM: int = 3  # minimum shared raters between items
SHRINK_ITEM: float = 3.0   # shrinkage for small overlaps

MAX_USERS: int = 500
MAX_ITEMS: int = 10000

K_USER: int = 20           # number of user neighbors
MIN_OVERLAP_USER: int = 3
SHRINK_USER: float = 3.0

METRIC: str = "cosine"
ALGO: str = "brute"

# optional damping on denominator
TAU_ITEM: float = 0.0
TAU_USER: float = 0.0

PR_THRESHOLD: float = 4
TOP_K: int = 30
K = 30
