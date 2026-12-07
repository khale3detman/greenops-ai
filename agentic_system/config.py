"""Heuristic thresholds. They mirror backend/main.py so both paths agree."""

EXTREME_HEAT_C = 33.0          # at or above => extreme heat
EXTREME_COLD_C = 5.0           # at or below => extreme cold
PEER_TOLERANCE_PCT = 12.0      # |target - peers_avg| <= this  => "moves with its peers"
MINOR_DEVIATION_PCT = 15.0     # below this, a peer-aligned deviation is not alarming
SUDDEN_JUMP_PCT = 25.0         # jump vs previous hourly reading considered "sudden"