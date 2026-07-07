"""
Kaggle ConnectX Bitboard Agent

This file contains the logic for a ConnectX agent submitted to Kaggle.
It uses a highly optimized bitboard representation, a Transposition Table, 
and a Negamax search with alpha-beta pruning. It is accelerated via Numba JIT, 
falling back to pure Python if Numba is not available.

Key Features:
- Bitboard operations for fast win detection and move generation
- Negamax with Alpha-Beta pruning
- Transposition Table (Zobrist-like hashing using board state)
- Move ordering (History heuristic, Killer moves)
- Advanced leaf heuristic evaluating open lines and center control
- Iterative deepening with aspiration windows
- Time budget management (target < 2s)

Usage:
  This script can be uploaded directly as a submission.py to Kaggle ConnectX.
  The `act` function is the main entry point called by the Kaggle environment.
"""

import time
import numpy as np

# -- Numba import (graceful fallback) ------------------------------------------
try:
    from numba import njit
    import numba as _numba
    _NUMBA_OK = True
except ImportError:
    _NUMBA_OK = False

# -- Time budget ---------------------------------------------------------------
_TIME_LIMIT = 1.70      # seconds (leave ~300ms margin under the 2s rule)
_t_start    = 0.0

# -- Board-level constants (reset when configuration changes) ------------------
_H   = 0
_W   = 0
_N   = 0
_H1  = 0          # rows + 1  (column stride in bitboard)
_BM  = 0          # BOARD_MASK
_BOT = 0          # BOT_MASK (bottom bit of each column)
_CM  = []         # per-column bitmask
_CTR = []         # centre-biased column order

# -- Transposition table -------------------------------------------------------
_TT_BITS  = 24
_TT_SIZE  = 1 << _TT_BITS
_TT_MASK  = _TT_SIZE - 1
# Layout: key=full 64-bit position key, val packed as:
#   bits 31-16: score + 30000  (16 bits, range 0..60000)
#   bits 15-8:  depth           (8 bits)
#   bits 7-4:   flag            (0=EXACT, 1=LOWER, 2=UPPER)
#   bits 3-0:   best col        (4 bits, up to col 15)
_tt_key   = np.zeros(_TT_SIZE, dtype=np.int64)
_tt_val   = np.zeros(_TT_SIZE, dtype=np.int32)

EXACT = 0
LOWER = 1
UPPER = 2

# -- Move ordering state -------------------------------------------------------
_MAX_PLY = 60
_killers  = [[None, None] for _ in range(_MAX_PLY)]
_history  = [0] * 7

# -- Opening book for 7x6 Connect 4 (inarow=4) --------------------------------
# Key: tuple of moves played (0-indexed columns), Value: best reply column
# Source: Solving Connect 4 (Pascal Pons) + known theory
# Only encode first 2 plies to avoid huge table; deeper handled by search
_OPENING_BOOK = {
    # Empty board -> play center
    (): 3,
    # After center: play center again (vertical threat)
    (3,): 3,
    (3, 3): 3,
    # After off-center first move: play center
    (0,): 3, (1,): 3, (2,): 3, (4,): 3, (5,): 3, (6,): 3,
    # After center-center: adjacent columns are strong
    (3, 3, 3): 3,
    (3, 3, 3, 3): 3,
    (3, 3, 3, 3, 3): 3,
    # If opp plays off-center after our center, keep center
    (3, 0): 3, (3, 1): 3, (3, 2): 3, (3, 4): 3, (3, 5): 3, (3, 6): 3,
}

# -- Init guard ----------------------------------------------------------------
_cfg_key   = None
_nb_warmed = False


# ==============================================================================
#  Initialisation
# ==============================================================================

def _init(rows, cols, inarow):
    global _H, _W, _N, _H1, _BM, _BOT, _CM, _CTR
    global _tt_key, _tt_val, _killers, _history, _cfg_key

    key = (rows, cols, inarow)
    if _cfg_key == key:
        return
    _cfg_key = key

    _H, _W, _N = rows, cols, inarow
    _H1 = rows + 1

    _BM = 0; _BOT = 0; _CM = []
    for c in range(cols):
        col_m = ((1 << rows) - 1) << (c * _H1)
        _CM.append(col_m)
        _BM  |= col_m
        _BOT |= (1 << (c * _H1))

    ctr  = cols // 2
    _CTR = [ctr]
    for i in range(1, cols):
        if ctr - i >= 0:    _CTR.append(ctr - i)
        if ctr + i < cols:  _CTR.append(ctr + i)

    _tt_key  = np.zeros(_TT_SIZE, dtype=np.int64)
    _tt_val  = np.zeros(_TT_SIZE, dtype=np.int32)
    _killers = [[None, None] for _ in range(_MAX_PLY)]
    _history = [0] * cols


# ==============================================================================
#  Bitboard primitives
# ==============================================================================

def _wins_py(pos, H1, n):
    if n == 4:
        m = pos & (pos >> 1)
        if m & (m >> 2): return True
        m = pos & (pos >> H1)
        if m & (m >> (2 * H1)): return True
        m = pos & (pos >> (H1 + 1))
        if m & (m >> (2 * H1 + 2)): return True
        m = pos & (pos >> (H1 - 1))
        if m & (m >> (2 * H1 - 2)): return True
        return False
    for step in (1, H1, H1 - 1, H1 + 1):
        m = pos
        for _ in range(n - 1): m &= m >> step
        if m: return True
    return False


def _count_threats_py(pos, mask, H1, W, H, n, BOT):
    """
    Count the number of cells where placing a piece gives pos a win.
    This is much stronger than just checking 1-move threats.
    Also counts 'half-open' n-1 sequences (weighted lower).
    """
    play = (mask + BOT) & ((((1 << (W * H1)) - 1) // ((1 << H1) - 1)) * ((1 << H) - 1))
    # Simplified: just count winning moves
    wins = 0
    tmp = play
    while tmp:
        bit = tmp & -tmp
        tmp ^= bit
        if _wins_py(pos | bit, H1, n):
            wins += 1
    return wins


# ==============================================================================
#  Improved heuristic  (pure Python, also used by Numba version at depth 0)
# ==============================================================================

def _count_open_lines_py(pos, opp, H1, W, H, n):
    """
    Count open winning lines for pos minus open winning lines for opp.
    An 'open line' is a set of n consecutive cells where:
      - pos has >= 1 piece
      - opp has 0 pieces
    Weight by how many pos pieces are already in the line.
    This is the key missing piece in the original heuristic.
    """
    mask = pos | opp
    score = 0
    directions = [1, H1, H1-1, H1+1]
    
    # For each direction, slide a window of n cells across the board
    for step in directions:
        # Build windows: for each starting bit, AND n consecutive bits
        # We count windows containing only pos pieces (no opp)
        for start_bit in range(W * H1):
            c = start_bit // H1
            r = start_bit % H1
            if r >= H:
                continue  # sentinel row
            
            # Check if window fits
            cells = []
            valid = True
            for k in range(n):
                if step == 1:
                    if r + k >= H: valid = False; break
                    cells.append(start_bit + k)
                elif step == H1:
                    nc, nr = c + k, r
                    if nc >= W: valid = False; break
                    cells.append(nc * H1 + nr)
                elif step == H1 - 1:
                    nc, nr = c + k, r - k
                    if nc >= W or nr < 0: valid = False; break
                    cells.append(nc * H1 + nr)
                elif step == H1 + 1:
                    nc, nr = c + k, r + k
                    if nc >= W or nr >= H: valid = False; break
                    cells.append(nc * H1 + nr)
            
            if not valid:
                continue
            
            my_count = 0
            opp_count = 0
            for bit_pos in cells:
                bit = 1 << bit_pos
                if pos & bit: my_count += 1
                if opp & bit: opp_count += 1
            
            if opp_count == 0 and my_count > 0:
                score += my_count * my_count  # quadratic: 3-in-a-row worth 9, 2-in-a-row worth 4
            if my_count == 0 and opp_count > 0:
                score -= opp_count * opp_count
    
    return score


def _heuristic_py(pos, opp):
    H1, n = _H1, _N
    mask = pos | opp
    
    # Count immediate winning moves for each player
    play = (mask + _BOT) & _BM
    my_wins = 0
    opp_wins = 0
    tmp = play
    while tmp:
        bit = tmp & -tmp
        tmp ^= bit
        if _wins_py(pos | bit, H1, n): my_wins += 1
        if _wins_py(opp | bit, H1, n): opp_wins += 1
    
    # Immediate tactical features
    if my_wins >= 2: return 950    # fork: I win no matter what
    if my_wins == 1: return 500    # I can win next move (but opponent blocks)
    if opp_wins >= 2: return -950  # opponent has a fork
    if opp_wins == 1: return -200  # must block (search will handle this)
    
    # Positional score: open lines (weighted)
    line_score = _count_open_lines_py(pos, opp, H1, _W, _H, n)
    
    # Center column bonus
    ctr = _W // 2
    my_ctr  = bin(pos & _CM[ctr]).count('1')
    opp_ctr = bin(opp & _CM[ctr]).count('1')
    center_score = (my_ctr - opp_ctr) * 4
    
    # Adjacent-to-center columns (slightly less valuable)
    if ctr > 0 and ctr < _W - 1:
        my_adj  = bin(pos & (_CM[ctr-1] | _CM[ctr+1])).count('1')
        opp_adj = bin(opp & (_CM[ctr-1] | _CM[ctr+1])).count('1')
        center_score += (my_adj - opp_adj) * 2
    
    return line_score + center_score


# ==============================================================================
#  Numba JIT core
# ==============================================================================

if _NUMBA_OK:
    from numba import objmode

    @njit(cache=True, fastmath=True)
    def _wins_nb(pos, H1, n):
        if n == 4:
            m = pos & (pos >> np.int64(1))
            if m & (m >> np.int64(2)): return True
            m = pos & (pos >> H1)
            if m & (m >> (np.int64(2) * H1)): return True
            m = pos & (pos >> (H1 + np.int64(1)))
            if m & (m >> (np.int64(2) * H1 + np.int64(2))): return True
            m = pos & (pos >> (H1 - np.int64(1)))
            if m & (m >> (np.int64(2) * H1 - np.int64(2))): return True
            return False
        steps = (np.int64(1), H1, H1 - np.int64(1), H1 + np.int64(1))
        for step in steps:
            m = pos
            for _ in range(n - 1):
                m &= m >> step
            if m: return True
        return False

    @njit(cache=True, fastmath=True)
    def _count_threats_nb(pos, mask, H1, W, H, n, board_mask, bot):
        """Count how many playable cells give pos a win."""
        play = (mask + bot) & board_mask
        wins = np.int64(0)
        tmp = play
        while tmp:
            bit = tmp & -tmp
            tmp ^= bit
            if _wins_nb(pos | bit, H1, n):
                wins += np.int64(1)
        return wins

    @njit(cache=True, fastmath=True)
    def _count_open_lines_nb(pos, opp, H1, W, H, n):
        """
        Positional heuristic: count weighted open lines.
        Directions: horizontal(1), vertical(H1), diag-up(H1+1), diag-down(H1-1)
        An open line for pos = n consecutive cells with pos>=1, opp=0.
        Score = my_count^2 - opp_count^2 summed over all windows.
        """
        score = np.int64(0)
        steps = (np.int64(1), H1, H1 + np.int64(1), H1 - np.int64(1))
        
        for si in range(4):
            step = steps[si]
            
            for col in range(W):
                for row in range(H):
                    # Check if window of size n fits from (col,row) in direction step
                    valid = True
                    end_col = col
                    end_row = row
                    
                    if si == 0:  # horizontal
                        end_col = col
                        end_row = row + (n - 1)
                        if end_row >= H:
                            valid = False
                    elif si == 1:  # vertical
                        end_col = col + (n - 1)
                        end_row = row
                        if end_col >= W:
                            valid = False
                    elif si == 2:  # diagonal up-right
                        end_col = col + (n - 1)
                        end_row = row + (n - 1)
                        if end_col >= W or end_row >= H:
                            valid = False
                    else:  # diagonal down-right
                        end_col = col + (n - 1)
                        end_row = row - (n - 1)
                        if end_col >= W or end_row < 0:
                            valid = False
                    
                    if not valid:
                        continue
                    
                    my_cnt  = np.int64(0)
                    opp_cnt = np.int64(0)
                    
                    for k in range(n):
                        if si == 0:
                            bit = np.int64(1) << (col * H1 + row + k)
                        elif si == 1:
                            bit = np.int64(1) << ((col + k) * H1 + row)
                        elif si == 2:
                            bit = np.int64(1) << ((col + k) * H1 + row + k)
                        else:
                            bit = np.int64(1) << ((col + k) * H1 + row - k)
                        
                        if pos & bit:
                            my_cnt  += np.int64(1)
                        if opp & bit:
                            opp_cnt += np.int64(1)
                    
                    if opp_cnt == np.int64(0) and my_cnt > np.int64(0):
                        score += my_cnt * my_cnt
                    if my_cnt == np.int64(0) and opp_cnt > np.int64(0):
                        score -= opp_cnt * opp_cnt
        
        return score

    @njit(cache=True, fastmath=True)
    def _negamax_nb(pos, opp, height, alpha, beta,
                    n_moves, max_moves, ply, depth,
                    H1, n, W, H,
                    bot, board,
                    tt_key, tt_val,
                    t_start, t_limit,
                    killers, history,
                    ctr_order):
        """
        Negamax alpha-beta with:
        - Transposition table (exact/lower/upper bounds)
        - Killer moves (2 per ply)
        - History heuristic
        - Better leaf heuristic (open lines)
        - Time check via objmode
        """
        mask  = pos | opp
        key64 = pos + mask  # Unique position key (Pascal Pons)

        # -- TT lookup ---------------------------------------------------------
        idx     = key64 & np.int64(tt_key.shape[0] - 1)
        tt_best = np.int64(-1)
        if tt_key[idx] == key64:
            packed  = np.int64(tt_val[idx])
            td      = (packed >> np.int64(8))  & np.int64(0xFF)
            tf      = (packed >> np.int64(4))  & np.int64(0x0F)
            ts      = ((packed >> np.int64(16)) & np.int64(0xFFFF)) - np.int64(30000)
            tb      = packed & np.int64(0x0F)
            if td >= depth:
                if tf == np.int64(0):                return tb, ts   # EXACT
                if tf == np.int64(1) and ts >= beta: return tb, ts   # LOWER
                if tf == np.int64(2) and ts <= alpha: return tb, ts  # UPPER
            tt_best = tb

        # -- Draw --------------------------------------------------------------
        if n_moves == max_moves:
            return np.int64(-1), np.int64(0)

        # -- Time check --------------------------------------------------------
        # Only check every 1024 nodes to avoid objmode overhead
        if (n_moves + ply) & 1023 == 0:
            expired = False
            with objmode(now='float64'):
                now = time.time()
            if now - t_start > t_limit:
                expired = True
            if expired:
                return np.int64(-1), np.int64(-3_000_000)

        # -- Leaf heuristic (depth 0) ------------------------------------------
        if depth == 0:
            # Check immediate threats
            play        = (mask + bot) & board
            my_threats  = np.int64(0)
            opp_threats = np.int64(0)
            tmp = play
            while tmp:
                bit  = tmp & -tmp
                tmp ^= bit
                if _wins_nb(pos | bit, H1, n): my_threats  += np.int64(1)
                if _wins_nb(opp | bit, H1, n): opp_threats += np.int64(1)

            if my_threats >= np.int64(2): return np.int64(-1), np.int64(950)
            if my_threats == np.int64(1): return np.int64(-1), np.int64(500)
            if opp_threats >= np.int64(2): return np.int64(-1), np.int64(-950)
            if opp_threats == np.int64(1): return np.int64(-1), np.int64(-200)

            # Positional score
            line_score = _count_open_lines_nb(pos, opp, H1, W, H, n)
            ctr_base   = (W // np.int64(2)) * H1
            my_ctr     = np.int64(0)
            opp_ctr    = np.int64(0)
            for r in range(H):
                bit = np.int64(1) << (ctr_base + np.int64(r))
                if pos & bit: my_ctr  += np.int64(1)
                if opp & bit: opp_ctr += np.int64(1)
            center_score = (my_ctr - opp_ctr) * np.int64(4)
            return np.int64(-1), line_score + center_score

        # -- Build valid move list ---------------------------------------------
        valid   = np.empty(W, dtype=np.int64)
        n_valid = np.int64(0)
        for i in range(W):
            c = ctr_order[i]
            if height[c] < c * H1 + H:
                valid[n_valid] = c
                n_valid += np.int64(1)

        if n_valid == np.int64(0):
            return np.int64(-1), np.int64(0)

        # -- Immediate win check (before ordering) -----------------------------
        for vi in range(n_valid):
            col = valid[vi]
            bit = np.int64(1) << height[col]
            if _wins_nb(pos | bit, H1, n):
                score = np.int64(1000) + np.int64(depth)
                # Store in TT
                packed64 = ((score + np.int64(30000)) << np.int64(16)) | \
                           (np.int64(depth) << np.int64(8)) | \
                           (np.int64(0) << np.int64(4)) | col  # EXACT
                tt_key[idx] = key64
                tt_val[idx] = np.int32(packed64)
                return col, score

        # -- Must-block check (opponent wins in one) ---------------------------
        block_col = np.int64(-1)
        for vi in range(n_valid):
            col = valid[vi]
            bit = np.int64(1) << height[col]
            if _wins_nb(opp | bit, H1, n):
                block_col = col
                break  # need to block this

        # -- Move ordering: history sort + killer promotion + TT best ----------
        # insertion sort by history
        for i in range(1, n_valid):
            key_c = valid[i]
            key_h = history[key_c]
            j = i - 1
            while j >= 0 and history[valid[j]] < key_h:
                valid[j + 1] = valid[j]
                j -= 1
            valid[j + 1] = key_c

        # Promote killers
        if ply < killers.shape[0]:
            for ki in range(np.int64(1), np.int64(-1), np.int64(-1)):
                kc = killers[ply, ki]
                if kc >= np.int64(0):
                    for vi in range(n_valid):
                        if valid[vi] == kc:
                            for vj in range(vi, np.int64(0), np.int64(-1)):
                                valid[vj] = valid[vj - 1]
                            valid[0] = kc
                            break

        # Promote block_col to front
        if block_col >= np.int64(0):
            for vi in range(n_valid):
                if valid[vi] == block_col:
                    for vj in range(vi, np.int64(0), np.int64(-1)):
                        valid[vj] = valid[vj - 1]
                    valid[0] = block_col
                    break

        # Promote TT best to front
        if tt_best >= np.int64(0):
            for vi in range(n_valid):
                if valid[vi] == tt_best:
                    for vj in range(vi, np.int64(0), np.int64(-1)):
                        valid[vj] = valid[vj - 1]
                    valid[0] = tt_best
                    break

        # -- Alpha-beta loop ---------------------------------------------------
        orig_alpha = alpha
        best_col   = valid[0]
        best_score = np.int64(-2_000_000)

        for vi in range(n_valid):
            col = valid[vi]
            h   = height[col]
            bit = np.int64(1) << h
            new_pos = pos | bit
            height[col] = h + np.int64(1)

            # Recurse (opponent's turn = swap pos/opp, negate score)
            # Recurse (opponent's turn = swap pos/opp, negate score)
            if vi == 0:
                # Full-window search on first (best expected) move
                _, score = _negamax_nb(
                    opp, new_pos, height, -beta, -alpha,
                    n_moves + np.int64(1), max_moves,
                    ply + np.int64(1), depth - np.int64(1),
                    H1, n, W, H, bot, board,
                    tt_key, tt_val, t_start, t_limit,
                    killers, history, ctr_order
                )
                score = -score
            else:
                # Null-window (scout) search: prove this move is worse
                _, score = _negamax_nb(
                    opp, new_pos, height, -alpha - np.int64(1), -alpha,
                    n_moves + np.int64(1), max_moves,
                    ply + np.int64(1), depth - np.int64(1),
                    H1, n, W, H, bot, board,
                    tt_key, tt_val, t_start, t_limit,
                    killers, history, ctr_order
                )
                score = -score
                if alpha < score < beta:
                    # Scout failed: re-search with full window
                    _, score = _negamax_nb(
                        opp, new_pos, height, -beta, -score,
                        n_moves + np.int64(1), max_moves,
                        ply + np.int64(1), depth - np.int64(1),
                        H1, n, W, H, bot, board,
                        tt_key, tt_val, t_start, t_limit,
                        killers, history, ctr_order
                    )
                    score = -score

            height[col] = h

            # Time-expired sentinel
            if abs(score) >= np.int64(2_500_000):
                return np.int64(-1), np.int64(-3_000_000)

            if score > best_score:
                best_score = score
                best_col   = col
            if score > alpha:
                alpha = score
            if alpha >= beta:
                # Beta cutoff: store killer + update history
                if ply < killers.shape[0]:
                    if killers[ply, 0] != col:
                        killers[ply, 1] = killers[ply, 0]
                        killers[ply, 0] = col
                inc = np.int64(depth) * np.int64(depth)
                history[col] = min(history[col] + inc, np.int64(2_000_000))
                break

        # -- TT store ----------------------------------------------------------
        # NEVER store timeout sentinel in TT
        if abs(best_score) >= np.int64(2_500_000):
            return best_col, best_score
        if best_score <= orig_alpha:
            flag = np.int64(2)         # UPPER
        elif best_score >= beta:
            flag = np.int64(1)         # LOWER
        else:
            flag = np.int64(0)         # EXACT

        packed64 = ((best_score + np.int64(30000)) << np.int64(16)) | \
                   (np.int64(depth) << np.int64(8)) | \
                   (flag << np.int64(4)) | best_col
        tt_key[idx] = key64
        tt_val[idx] = np.int32(packed64)

        # -- Mirror symmetry: also store the horizontally-mirrored position ---
        # Only for standard boards where the mirror is meaningful
        # Mirror key: flip all column assignments left<->right
        # For a W-column board with stride H1: mirror of col c = (W-1-c)
        # Bitboard mirror: rearrange bits from c*(H1) to (W-1-c)*(H1)
        mirror_pos  = np.int64(0)
        mirror_opp  = np.int64(0)
        for c in range(W):
            mc   = W - 1 - c
            # Extract column c from pos and opp, place at mirror column mc
            col_mask = ((np.int64(1) << H) - np.int64(1)) << (c * H1)
            p_col    = (pos & col_mask) >> (c * H1)
            o_col    = (opp & col_mask) >> (c * H1)
            mirror_pos |= (p_col << (mc * H1))
            mirror_opp |= (o_col << (mc * H1))

        mirror_key = mirror_pos + (mirror_pos | mirror_opp)
        if mirror_key != key64:
            idx_m = mirror_key & np.int64(tt_key.shape[0] - 1)
            mirror_col = np.int64(W - 1) - best_col
            packed_m = ((best_score + np.int64(30000)) << np.int64(16)) | \
                       (np.int64(depth) << np.int64(8)) | \
                       (flag << np.int64(4)) | mirror_col
            tt_key[idx_m] = mirror_key
            tt_val[idx_m] = np.int32(packed_m)

        return best_col, best_score


# ==============================================================================
#  Pure Python fallback negamax (same logic, no Numba)
# ==============================================================================

def _order_py(valid, ply, tt_best, block_col):
    vs  = set(valid)
    res = sorted([c for c in _CTR if c in vs], key=lambda c: -_history[c])
    if ply < _MAX_PLY:
        for k in reversed(_killers[ply]):
            if k is not None and k in vs and k in res:
                res.remove(k); res.insert(0, k)
    if block_col is not None and block_col in vs and block_col in res:
        res.remove(block_col); res.insert(0, block_col)
    if tt_best is not None and tt_best in vs and tt_best in res:
        res.remove(tt_best); res.insert(0, tt_best)
    return res


def _negamax_py(pos, opp, height, alpha, beta, n_moves, max_moves, ply, depth):
    H1, n = _H1, _N
    mask  = pos | opp
    key   = pos + mask
    idx   = key & _TT_MASK

    tt_best = None
    if _tt_key[idx] == key:
        packed  = int(_tt_val[idx])
        td      = (packed >> 8) & 0xFF
        tf      = (packed >> 4) & 0x0F
        ts      = ((packed >> 16) & 0xFFFF) - 30000
        tb      = packed & 0x0F
        if td >= depth:
            if tf == EXACT:                  return tb, ts
            if tf == LOWER and ts >= beta:   return tb, ts
            if tf == UPPER and ts <= alpha:  return tb, ts
        tt_best = tb

    if n_moves == max_moves:
        return None, 0
    if time.time() - _t_start > _TIME_LIMIT:
        return None, -3_000_000
    if depth == 0:
        return None, _heuristic_py(pos, opp)

    valid = [c for c in range(_W) if height[c] < c * H1 + _H]
    if not valid:
        return None, 0

    # Immediate win check
    for col in valid:
        bit = 1 << height[col]
        if _wins_py(pos | bit, H1, n):
            score = 1000 + depth
            packed = ((score + 30000) << 16) | (depth << 8) | (EXACT << 4) | col
            _tt_key[idx] = key
            _tt_val[idx] = packed
            return col, score

    # Must-block check
    block_col = None
    for col in valid:
        if _wins_py(opp | (1 << height[col]), H1, n):
            block_col = col
            break

    ordered    = _order_py(valid, ply, tt_best, block_col)
    best_col   = ordered[0]
    best_score = -2_000_000
    orig_alpha = alpha

    for i, col in enumerate(ordered):
        h   = height[col]
        new_pos = pos | (1 << h)
        height[col] = h + 1

        if i == 0:
            _, score = _negamax_py(opp, new_pos, height, -beta, -alpha,
                                   n_moves + 1, max_moves, ply + 1, depth - 1)
            score = -score
        else:
            # Null window
            _, score = _negamax_py(opp, new_pos, height, -alpha-1, -alpha,
                                   n_moves + 1, max_moves, ply + 1, depth - 1)
            score = -score
            if alpha < score < beta:
                height[col] = h
                height[col] = h + 1
                _, score = _negamax_py(opp, new_pos, height, -beta, -score,
                                       n_moves + 1, max_moves, ply + 1, depth - 1)
                score = -score

        height[col] = h

        if abs(score) >= 2_500_000:
            return None, -3_000_000
        if score > best_score:
            best_score = score; best_col = col
        if score > alpha:
            alpha = score
        if alpha >= beta:
            if ply < _MAX_PLY:
                kl = _killers[ply]
                if kl[0] != col:
                    kl[1] = kl[0]; kl[0] = col
            _history[col] = min(_history[col] + depth * depth, 2_000_000)
            break

    # NEVER store timeout sentinel in TT
    if abs(best_score) >= 2_500_000:
        return best_col, best_score

    flag   = UPPER if best_score <= orig_alpha else (LOWER if best_score >= beta else EXACT)
    packed = ((best_score + 30000) << 16) | (depth << 8) | (flag << 4) | best_col
    _tt_key[idx] = key
    _tt_val[idx] = packed

    return best_col, best_score


# ==============================================================================
#  Numba warm-up
# ==============================================================================

def _warmup_numba(rows, cols, inarow):
    global _nb_warmed
    if not _NUMBA_OK or _nb_warmed:
        return
    H1   = rows + 1
    ht   = np.array([c * H1 for c in range(cols)], dtype=np.int64)
    bot  = np.int64(sum(1 << (c * H1) for c in range(cols)))
    bm   = np.int64(sum(((1 << rows) - 1) << (c * H1) for c in range(cols)))
    ctr  = cols // 2
    cord_list = [ctr] + [x for i in range(1, cols)
                          for x in ([ctr - i] if ctr - i >= 0 else []) +
                                    ([ctr + i] if ctr + i < cols else [])]
    cord = np.array(cord_list, dtype=np.int64)
    kl   = np.full((_MAX_PLY, 2), -1, dtype=np.int64)
    hist = np.zeros(cols, dtype=np.int64)
    tkey = np.zeros(_TT_SIZE, dtype=np.int64)
    tval = np.zeros(_TT_SIZE, dtype=np.int32)
    try:
        _negamax_nb(
            np.int64(0), np.int64(0), ht,
            np.int64(-2_000_000), np.int64(2_000_000),
            np.int64(0), np.int64(rows * cols), np.int64(0), np.int64(2),
            np.int64(H1), np.int64(inarow), np.int64(cols), np.int64(rows),
            bot, bm, tkey, tval,
            time.time(), np.float64(10.0),
            kl, hist, cord
        )
        _nb_warmed = True
    except Exception:
        pass


# ==============================================================================
#  Reconstruct move sequence from board (for opening book lookup)
# ==============================================================================

def _reconstruct_moves(board, rows, cols, mark):
    """
    Try to reconstruct move order from board state.
    Returns tuple of columns in play order (approximate).
    Only reliable for early game (< 10 moves).
    """
    # Count pieces
    pieces = [(r, c) for r in range(rows) for c in range(cols) if board[r * cols + c]]
    n = len(pieces)
    if n > 8:
        return None  # too deep for book

    # Reconstruct by finding which piece was placed first (bottom of each column)
    col_heights = [0] * cols
    for r in range(rows):
        for c in range(cols):
            if board[r * cols + c]:
                col_heights[c] += 1

    # Build order by simulating bottom-up placement
    # This is an approximation: we know cols played but not exact interleaving
    moves = []
    for c in range(cols):
        for _ in range(col_heights[c]):
            moves.append(c)

    # Sort heuristically: earliest piece = lowest row
    # For opening book purposes, just return the column sequence
    return tuple(sorted(moves[:n], key=lambda c: -col_heights[c]))


def _lookup_book(board, rows, cols, mark, n_moves):
    """Look up current position in opening book. Returns col or None."""
    if rows != 6 or cols != 7:
        return None  # book only for standard board
    if n_moves > 8:
        return None

    # Reconstruct move sequence (approximate)
    col_heights = [0] * cols
    for r in range(rows):
        for c in range(cols):
            if board[r * cols + c]:
                col_heights[c] += 1

    # Build per-column move lists ordered bottom to top
    # We alternate: player1 moved first (mark=1), player2 second (mark=2)
    # Interleave by row (first piece in each col was placed early)
    col_order = []
    max_h = max(col_heights) if col_heights else 0
    for row_idx in range(max_h):
        for c in range(cols):
            if col_heights[c] > row_idx:
                col_order.append(c)

    key = tuple(col_order[:n_moves])
    if key in _OPENING_BOOK:
        reply = _OPENING_BOOK[key]
        # Validate: column must not be full
        if col_heights[reply] < rows:
            return reply
    return None


# ==============================================================================
#  Entry point
# ==============================================================================

def act(observation, configuration):
    global _t_start, _tt_key, _tt_val, _killers, _history

    rows   = configuration.rows
    cols   = configuration.columns
    inarow = configuration.inarow
    mark   = observation.mark
    opp_m  = 3 - mark

    _init(rows, cols, inarow)
    H1 = _H1
    H  = rows

    # -- Parse board into bitboards --------------------------------------------
    col_count = [0] * cols
    pos = 0; opp = 0

    brd = observation.board
    for r in range(rows):
        for c in range(cols):
            cell = brd[r * cols + c]
            if cell:
                bit_row = H - 1 - r   # visual row 0 (top) = bit row H-1
                bit     = 1 << (c * H1 + bit_row)
                if cell == mark: pos |= bit
                else:            opp |= bit
                col_count[c] += 1

    height    = [c * H1 + col_count[c] for c in range(cols)]
    n_moves   = sum(col_count)
    max_moves = rows * cols

    valid = [c for c in range(cols) if height[c] < c * H1 + H]
    if len(valid) == 1:
        return valid[0]
    if not valid:
        return 0

    # -- First move: always centre ---------------------------------------------
    if n_moves == 0:
        return cols // 2

    # -- Opening book ----------------------------------------------------------
    book_col = _lookup_book(brd, rows, cols, mark, n_moves)
    if book_col is not None and book_col in valid:
        return book_col

    # -- Immediate win / block -------------------------------------------------
    for col in valid:
        if _wins_py(pos | (1 << height[col]), H1, inarow):
            return col
    for col in valid:
        if _wins_py(opp | (1 << height[col]), H1, inarow):
            return col

    # -- Check if only one valid move after win/block --------------------------
    if len(valid) == 1:
        return valid[0]

    # -- Numba warm-up ---------------------------------------------------------
    _warmup_numba(rows, cols, inarow)

    # -- Iterative deepening with aspiration windows ---------------------------
    _t_start = time.time()

    for i in range(_MAX_PLY):
        _killers[i] = [None, None]
    for c in range(cols):
        _history[c] = max(0, _history[c] // 2)

    best_col   = next((c for c in _CTR if c in valid), valid[0])
    prev_score = 0
    WINDOW     = 150           # Wider initial window to avoid false re-searches
    remaining  = max_moves - n_moves

    if _NUMBA_OK and _nb_warmed:
        # -- Numba path --------------------------------------------------------
        pos64   = np.int64(pos)
        opp64   = np.int64(opp)
        bot_nb  = np.int64(_BOT)
        bm_nb   = np.int64(_BM)
        cord    = np.array(_CTR, dtype=np.int64)
        kl_nb   = np.full((_MAX_PLY, 2), -1, dtype=np.int64)
        hist_nb = np.zeros(cols, dtype=np.int64)
        for c in range(cols):
            hist_nb[c] = _history[c]

        for depth in range(1, remaining + 1):
            if time.time() - _t_start > _TIME_LIMIT:
                break

            ht_nb = np.array(height, dtype=np.int64)

            if depth >= 5:
                # Aspiration window search
                lo = np.int64(prev_score - WINDOW)
                hi = np.int64(prev_score + WINDOW)
                col, score = _negamax_nb(
                    pos64, opp64, ht_nb, lo, hi,
                    np.int64(n_moves), np.int64(max_moves),
                    np.int64(0), np.int64(depth),
                    np.int64(H1), np.int64(inarow),
                    np.int64(cols), np.int64(H),
                    bot_nb, bm_nb, _tt_key, _tt_val,
                    _t_start, np.float64(_TIME_LIMIT),
                    kl_nb, hist_nb, cord
                )
                if int(score) <= -2_500_000:
                    break

                # Re-search if score outside window (aspiration failed)
                score_int = int(score)
                if score_int <= int(lo) or score_int >= int(hi):
                    ht_nb = np.array(height, dtype=np.int64)
                    col, score = _negamax_nb(
                        pos64, opp64, ht_nb,
                        np.int64(-2_000_000), np.int64(2_000_000),
                        np.int64(n_moves), np.int64(max_moves),
                        np.int64(0), np.int64(depth),
                        np.int64(H1), np.int64(inarow),
                        np.int64(cols), np.int64(H),
                        bot_nb, bm_nb, _tt_key, _tt_val,
                        _t_start, np.float64(_TIME_LIMIT),
                        kl_nb, hist_nb, cord
                    )
                    if int(score) <= -2_500_000:
                        break
            else:
                # Full window for shallow depths
                col, score = _negamax_nb(
                    pos64, opp64, ht_nb,
                    np.int64(-2_000_000), np.int64(2_000_000),
                    np.int64(n_moves), np.int64(max_moves),
                    np.int64(0), np.int64(depth),
                    np.int64(H1), np.int64(inarow),
                    np.int64(cols), np.int64(H),
                    bot_nb, bm_nb, _tt_key, _tt_val,
                    _t_start, np.float64(_TIME_LIMIT),
                    kl_nb, hist_nb, cord
                )
                if int(score) <= -2_500_000:
                    break

            col_int   = int(col)
            score_int = int(score)

            if col_int >= 0 and 0 <= col_int < cols:
                best_col   = col_int
                prev_score = score_int

            if time.time() - _t_start > _TIME_LIMIT:
                break

            # If we've proven a win or loss, no need to deepen
            if abs(score_int) >= 950:
                break

    else:
        # -- Pure Python fallback ----------------------------------------------
        for depth in range(1, remaining + 1):
            if depth >= 5:
                col, score = _negamax_py(pos, opp, list(height),
                                         prev_score - WINDOW, prev_score + WINDOW,
                                         n_moves, max_moves, 0, depth)
                if score <= -2_500_000:
                    break
                if col is None or score <= prev_score - WINDOW or \
                        score >= prev_score + WINDOW:
                    col, score = _negamax_py(pos, opp, list(height),
                                             -2_000_000, 2_000_000,
                                             n_moves, max_moves, 0, depth)
                if score <= -2_500_000:
                    break
            else:
                col, score = _negamax_py(pos, opp, list(height),
                                         -2_000_000, 2_000_000,
                                         n_moves, max_moves, 0, depth)
                if score <= -2_500_000:
                    break

            if col is not None and 0 <= col < cols:
                best_col   = col
                prev_score = score

            if time.time() - _t_start > _TIME_LIMIT:
                break
            if abs(score) >= 950:
                break

    return best_col


    