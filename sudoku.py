import time
import numpy as np
from itertools import product

'''
The core Sudoku solving algorithm utilizes Knuth's Algorithm X taken from (https://www.cs.mcgill.ca/~aassaf9/python/sudoku.txt) and licensed under the GNU General Public License.
'''

SOLVE_TIMEOUT = 2.0   # Prevents the solver from running indefinitely

# Custom Exception to break out of the deep recursion instantly
class TimeoutException(Exception):
    pass

def solve_sudoku(size, grid, start_time):
    R, C = size
    N    = R * C

    X = (
        [("rc", (r, c)) for r, c in product(range(N), range(N))]
      + [("rn", (r, n)) for r, n in product(range(N), range(1, N + 1))]
      + [("cn", (c, n)) for c, n in product(range(N), range(1, N + 1))]
      + [("bn", (b, n)) for b, n in product(range(N), range(1, N + 1))]
    )
    Y = {}
    for r, c, n in product(range(N), range(N), range(1, N + 1)):
        b = (r // R) * R + (c // C)     #Box number
        Y[(r, c, n)] = [("rc", (r, c)), ("rn", (r, n)), ("cn", (c, n)), ("bn", (b, n))]

    X, Y = _exact_cover(X, Y)
    for r, row in enumerate(grid):
        for c, digit in enumerate(row):
            if digit:
                _select(X, Y, (r, c, digit))

    # Pass the start_time down into the recursive solver
    for solution in _solve(X, Y, [], start_time):
        for r, c, n in solution:
            grid[r][c] = n
        yield grid


def _exact_cover(X, Y):
    X = {j: set() for j in X}
    for move, constraints in Y.items():
        for con in constraints:
            X[con].add(move)
    return X, Y


def _solve(X, Y, partial, start_time):
    
    # NATIVE TIMEOUT CHECK: Circuit breaker for bad puzzles
    if time.time() - start_time > SOLVE_TIMEOUT:
        raise TimeoutException("Solver timed out")

    if not X:
        yield list(partial)
    else:
        col = min(X, key=lambda c: len(X[c]))
        for move in list(X[col]):
            partial.append(move)
            cols = _select(X, Y, move)
            yield from _solve(X, Y, partial, start_time)
            _deselect(X, Y, move, cols)
            partial.pop()


def _select(X, Y, move):
    cols = []
    for con in Y[move]:
        for m in X[con]:
            for other in Y[m]:
                if other != con:
                    X[other].discard(m)
        cols.append(X.pop(con))
    return cols


def _deselect(X, Y, move, cols):
    for con in reversed(Y[move]):
        X[con] = cols.pop()
        for m in X[con]:
            for other in Y[m]:
                if other != con:
                    X[other].add(m)


def solve_wrapper(puzzle_string):
    if 81 - puzzle_string.count('0') < 17:
        return None, None

    start  = time.time()
    grid   = np.array([int(c) for c in puzzle_string], dtype=int).reshape(9, 9)

    try:
        # Will naturally raise a TimeoutException if it takes too long.
        sols = list(solve_sudoku((3, 3), grid, start))
        
        if sols:
            solved = ''.join(str(d) for row in sols[0] for d in row)
            return solved, f"Solved in {time.time() - start:.4f}s"
            
    except TimeoutException:
        pass # The puzzle was too complex or invalid and aborted successfully.
    except Exception:
        pass # Catch any other layout errors

    return None, None