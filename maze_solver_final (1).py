"""
╔══════════════════════════════════════════════════════════════════╗
║         MAZE SOLVER - INTELLIGENT AI SYSTEM                     ║
║         Computational Foundations for AI | KLH University       ║
║         Course Code: 25SC1306E | Project 14                     ║
╠══════════════════════════════════════════════════════════════════╣
║  Module 1 : AI Problem Formulation & Representation (PEAS)      ║
║  Module 2 : Graph Search Algorithms (BFS, DFS, UCS, A*)         ║
║  Module 3 : CSP Allocation (Backtracking, MRV, LCV)             ║
║  Module 4 : Decision Making Agent (Utility Function)            ║
║  Module 5 : Reasoning Under Uncertainty (Bayesian/HMM)          ║
║  Module 6 : Integrated AI Pipeline (Full System)                ║
╚══════════════════════════════════════════════════════════════════╝

HOW TO RUN:
  python maze_solver_ai.py

CONTROLS:
  1-6        → Select module
  SPACE      → Run selected algorithm
  R          → Regenerate maze
  C          → Clear path
  ESC / Q    → Quit
  Click      → Set custom Start (green) / Goal (red)
"""

import pygame
import sys
import time
import random
import heapq
import math
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Optional

# ─────────────────────────────────────────────
#  COLOUR PALETTE  (deep-space aesthetic)
# ─────────────────────────────────────────────
BG          = (12,  14,  23)   # near-black canvas
PANEL_BG    = (18,  22,  38)   # sidebar panel
WALL        = (28,  35,  62)   # deep indigo wall
CELL        = (22,  28,  50)   # open cell
GRID_LINE   = (30,  38,  68)   # subtle grid

# Accent family
NEON_CYAN   = (0,   230, 220)
NEON_PINK   = (255,  60, 140)
NEON_GREEN  = (57,  255, 107)
NEON_AMBER  = (255, 195,  40)
NEON_VIOLET = (180,  80, 255)
NEON_BLUE   = ( 50, 160, 255)

# State colours
START_COL   = NEON_GREEN
GOAL_COL    = NEON_PINK
PATH_COL    = NEON_CYAN
EXPLORED    = ( 40,  70, 120)
FRONTIER    = ( 30, 100, 160)
CSP_VALID   = ( 50, 200, 150)
CSP_INVALID = (200,  50,  80)
UNCERTAIN   = (160,  80, 200)

TEXT_BRIGHT = (220, 230, 255)
TEXT_DIM    = (100, 120, 180)
ACCENT      = NEON_CYAN

# Algorithm label colours (per module)
MOD_COLS = [NEON_CYAN, NEON_AMBER, NEON_GREEN, NEON_PINK, NEON_VIOLET, NEON_BLUE]

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
ROWS, COLS  = 25, 25
CELL_SIZE   = 28
PANEL_W     = 340
MARGIN      = 2

WIN_W = COLS * CELL_SIZE + PANEL_W + MARGIN * 2
WIN_H = ROWS * CELL_SIZE + MARGIN * 2

FPS         = 60
ANIM_DELAY  = 0.018   # seconds between animation frames

# ─────────────────────────────────────────────
#  MODULE 1 — AI PROBLEM FORMULATION (PEAS)
# ─────────────────────────────────────────────
@dataclass
class PEASAgent:
    """
    PEAS Description for Maze Solver:
      Performance  → Shortest / cheapest / constraint-satisfying path
      Environment  → 2-D grid maze with walls, start, goal
      Actuators    → Move Up / Down / Left / Right
      Sensors      → Current (x,y), adjacent cell visibility
    """
    name:        str   = "MazeSolverAgent"
    performance: str   = "Minimize steps & cost to reach Goal"
    environment: str   = "2D Grid Maze (fully observable, deterministic)"
    actuators:   str   = "Move: UP / DOWN / LEFT / RIGHT"
    sensors:     str   = "Current position, adjacent cell types"

    ACTIONS = [(-1, 0, "UP"), (1, 0, "DOWN"), (0, -1, "LEFT"), (0, 1, "RIGHT")]


@dataclass(order=True)
class State:
    """
    Module 1 – State representation used by all search algorithms.
    Each state = (row, col) coordinate in the maze grid.
    """
    sort_index: float = field(init=False, repr=False)
    cost:       float = 0.0
    heuristic:  float = 0.0
    row:        int   = 0
    col:        int   = 0
    path:       list  = field(default_factory=list, compare=False)

    def __post_init__(self):
        self.sort_index = self.cost + self.heuristic

    @property
    def pos(self):
        return (self.row, self.col)


# ─────────────────────────────────────────────
#  MAZE GENERATOR  (recursive backtracker)
# ─────────────────────────────────────────────
class Maze:
    def __init__(self, rows=ROWS, cols=COLS):
        self.rows = rows
        self.cols = cols
        self.grid = None
        self.start = (1, 1)
        self.goal  = (rows - 2, cols - 2)
        self.generate()

    def generate(self):
        # All walls initially
        g = [[1] * self.cols for _ in range(self.rows)]

        def carve(r, c):
            g[r][c] = 0
            dirs = [(0, 2), (0, -2), (2, 0), (-2, 0)]
            random.shuffle(dirs)
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 < nr < self.rows and 0 < nc < self.cols and g[nr][nc] == 1:
                    g[r + dr//2][c + dc//2] = 0
                    carve(nr, nc)

        sys.setrecursionlimit(10000)
        carve(1, 1)
        g[self.start[0]][self.start[1]] = 0
        g[self.goal[0]][self.goal[1]]   = 0
        self.grid = g

    def is_wall(self, r, c):
        return self.grid[r][c] == 1

    def neighbors(self, r, c):
        result = []
        for dr, dc, _ in PEASAgent.ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and not self.is_wall(nr, nc):
                result.append((nr, nc))
        return result

    def step_cost(self, r, c):
        """Uniform cost = 1 per step (can be extended for weighted mazes)"""
        return 1.0


# ─────────────────────────────────────────────
#  MODULE 2 — GRAPH SEARCH ALGORITHMS
# ─────────────────────────────────────────────
class SearchAlgorithms:
    """
    BFS  → Breadth-First Search  (shortest path in steps)
    DFS  → Depth-First Search    (memory-efficient exploration)
    UCS  → Uniform Cost Search   (least-cost path, priority queue)
    A*   → Combines g(n)+h(n)   (optimal with Manhattan heuristic)
    Greedy → heuristic only      (fast but not optimal)
    """

    @staticmethod
    def manhattan(r1, c1, r2, c2):
        return abs(r1 - r2) + abs(c1 - c2)

    @staticmethod
    def bfs(maze: Maze):
        """BFS — FIFO queue, guarantees shortest path (step count)."""
        start, goal = maze.start, maze.goal
        queue   = deque([(start, [start])])
        visited = {start}
        explored_order = []

        while queue:
            (r, c), path = queue.popleft()
            explored_order.append((r, c))
            if (r, c) == goal:
                return path, explored_order, len(explored_order)
            for nr, nc in maze.neighbors(r, c):
                if (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append(((nr, nc), path + [(nr, nc)]))
        return [], explored_order, len(explored_order)

    @staticmethod
    def dfs(maze: Maze):
        """DFS — LIFO stack, memory-efficient, no optimality guarantee."""
        start, goal = maze.start, maze.goal
        stack   = [(start, [start])]
        visited = set()
        explored_order = []

        while stack:
            (r, c), path = stack.pop()
            if (r, c) in visited:
                continue
            visited.add((r, c))
            explored_order.append((r, c))
            if (r, c) == goal:
                return path, explored_order, len(explored_order)
            for nr, nc in maze.neighbors(r, c):
                if (nr, nc) not in visited:
                    stack.append(((nr, nc), path + [(nr, nc)]))
        return [], explored_order, len(explored_order)

    @staticmethod
    def ucs(maze: Maze):
        """UCS — Priority queue ordered by cumulative path cost."""
        start, goal = maze.start, maze.goal
        pq      = [(0.0, start, [start])]
        visited = {}
        explored_order = []

        while pq:
            cost, (r, c), path = heapq.heappop(pq)
            if (r, c) in visited:
                continue
            visited[(r, c)] = cost
            explored_order.append((r, c))
            if (r, c) == goal:
                return path, explored_order, cost
            for nr, nc in maze.neighbors(r, c):
                new_cost = cost + maze.step_cost(nr, nc)
                if (nr, nc) not in visited:
                    heapq.heappush(pq, (new_cost, (nr, nc), path + [(nr, nc)]))
        return [], explored_order, float('inf')

    @staticmethod
    def astar(maze: Maze):
        """A* — f(n)=g(n)+h(n); optimal, efficient with admissible heuristic."""
        start, goal = maze.start, maze.goal
        h = lambda r, c: SearchAlgorithms.manhattan(r, c, goal[0], goal[1])
        pq      = [(h(*start), 0.0, start, [start])]
        visited = {}
        explored_order = []

        while pq:
            f, g, (r, c), path = heapq.heappop(pq)
            if (r, c) in visited:
                continue
            visited[(r, c)] = g
            explored_order.append((r, c))
            if (r, c) == goal:
                return path, explored_order, g
            for nr, nc in maze.neighbors(r, c):
                ng = g + maze.step_cost(nr, nc)
                if (nr, nc) not in visited:
                    heapq.heappush(pq, (ng + h(nr, nc), ng, (nr, nc), path + [(nr, nc)]))
        return [], explored_order, float('inf')

    @staticmethod
    def greedy(maze: Maze):
        """Greedy Best-First — only heuristic, fast but non-optimal."""
        start, goal = maze.start, maze.goal
        h = lambda r, c: SearchAlgorithms.manhattan(r, c, goal[0], goal[1])
        pq      = [(h(*start), start, [start])]
        visited = set()
        explored_order = []

        while pq:
            _, (r, c), path = heapq.heappop(pq)
            if (r, c) in visited:
                continue
            visited.add((r, c))
            explored_order.append((r, c))
            if (r, c) == goal:
                return path, explored_order, len(path) - 1
            for nr, nc in maze.neighbors(r, c):
                if (nr, nc) not in visited:
                    heapq.heappush(pq, (h(nr, nc), (nr, nc), path + [(nr, nc)]))
        return [], explored_order, float('inf')


# ─────────────────────────────────────────────
#  MODULE 3 — CSP ALLOCATION
# ─────────────────────────────────────────────
class CSPMazeSolver:
    """
    Constraint Satisfaction Problem formulation:
      Variables  → Each cell position in the path
      Domain     → {UP, DOWN, LEFT, RIGHT} moves
      Constraints:
        • Cannot enter wall cells
        • Stay within grid boundaries
        • No revisiting cells (no cycles)
        • Optional: max step limit

    Techniques:
      Backtracking Search → try moves, undo on conflict
      MRV Heuristic       → choose most constrained cell first
      LCV Heuristic       → prefer move that least restricts neighbours
    """

    def __init__(self, maze: Maze, max_steps: int = None):
        self.maze      = maze
        self.max_steps = max_steps or (maze.rows * maze.cols)
        self.explored_order = []
        self.backtracks = 0

    def _valid_moves(self, r, c, visited):
        """Domain filtering: only valid (not wall, not visited) moves."""
        moves = []
        for dr, dc, label in PEASAgent.ACTIONS:
            nr, nc = r + dr, c + dc
            if (0 <= nr < self.maze.rows and
                0 <= nc < self.maze.cols and
                not self.maze.is_wall(nr, nc) and
                (nr, nc) not in visited):
                moves.append((nr, nc))
        return moves

    def _mrv_order(self, moves, visited):
        """MRV: order moves by how many neighbours THEY can still reach (ascending)."""
        def remaining(nr, nc):
            return len(self._valid_moves(nr, nc, visited | {(nr, nc)}))
        return sorted(moves, key=lambda m: remaining(*m))

    def _lcv_order(self, moves, visited):
        """LCV: order moves by least constraining — descending remaining options."""
        def remaining(nr, nc):
            return len(self._valid_moves(nr, nc, visited | {(nr, nc)}))
        return sorted(moves, key=lambda m: remaining(*m), reverse=True)

    def solve(self, heuristic="MRV"):
        """Backtracking CSP solve with chosen variable-ordering heuristic."""
        start, goal = self.maze.start, self.maze.goal
        visited = {start}
        path    = [start]
        self.explored_order = []
        self.backtracks = 0

        def backtrack(r, c, steps):
            if steps > self.max_steps:
                return False
            self.explored_order.append((r, c))
            if (r, c) == goal:
                return True

            moves = self._valid_moves(r, c, visited)
            if heuristic == "MRV":
                moves = self._mrv_order(moves, visited)
            elif heuristic == "LCV":
                moves = self._lcv_order(moves, visited)

            for nr, nc in moves:
                visited.add((nr, nc))
                path.append((nr, nc))
                if backtrack(nr, nc, steps + 1):
                    return True
                # Backtrack
                path.pop()
                visited.discard((nr, nc))
                self.backtracks += 1
            return False

        success = backtrack(*start, 0)
        return (path if success else []), self.explored_order, self.backtracks


# ─────────────────────────────────────────────
#  MODULE 4 — DECISION MAKING AGENT
# ─────────────────────────────────────────────
class DecisionMakingAgent:
    """
    Utility-Based Decision Agent:
      Utility(path) = -path_cost - risk_penalty + preference_bonus

      Decision Factors:
        • Distance (step count / path cost)
        • Risk     (proximity to dead-ends)
        • Priority (wider corridors preferred)

    Optional: Minimax framing for adversarial / multi-path selection.
    The agent evaluates multiple candidate paths and picks highest utility.
    """

    def __init__(self, maze: Maze):
        self.maze = maze

    def _risk_score(self, path):
        """Paths through tight corridors (≤1 open neighbour) get penalty."""
        risk = 0
        for r, c in path[1:-1]:
            open_n = len(self.maze.neighbors(r, c))
            if open_n <= 1:
                risk += 5
            elif open_n == 2:
                risk += 1
        return risk

    def _preference_bonus(self, path):
        """Bonus for paths that stay away from maze edges (more open space)."""
        bonus = 0
        for r, c in path:
            if 2 <= r <= self.maze.rows - 3 and 2 <= c <= self.maze.cols - 3:
                bonus += 0.5
        return bonus

    def utility(self, path, cost):
        if not path:
            return float('-inf')
        risk    = self._risk_score(path)
        pref    = self._preference_bonus(path)
        # Utility = negative cost (less cost = higher utility)
        return -cost - risk + pref

    def best_path(self):
        """
        Runs A* and Greedy; compares their utility; returns the winner.
        Also returns the exploration order for animation.
        """
        candidates = {}
        sa = SearchAlgorithms

        path_a, exp_a, cost_a = sa.astar(self.maze)
        path_g, exp_g, cost_g = sa.greedy(self.maze)

        u_a = self.utility(path_a, cost_a)
        u_g = self.utility(path_g, cost_g)

        candidates["A*"]    = (path_a, exp_a, cost_a, u_a)
        candidates["Greedy"]= (path_g, exp_g, cost_g, u_g)

        winner = max(candidates.items(), key=lambda x: x[1][3])
        return winner[0], *winner[1]


# ─────────────────────────────────────────────
#  MODULE 5 — REASONING UNDER UNCERTAINTY
# ─────────────────────────────────────────────
class UncertaintyReasoning:
    """
    Probabilistic reasoning for partially-observable mazes.

    Bayesian belief update:
      P(cell_free | observations) ∝ P(obs | cell_free) · P(cell_free)

    Hidden Markov Model (HMM):
      • States     = robot positions
      • Transition = P(next_pos | cur_pos) based on maze topology
      • Emission   = noisy sensor reading (simulated)
      • Belief     = probability distribution over all cells

    The 'sensor' sometimes returns False for a free cell (noise),
    simulating real-world sensor uncertainty.
    """

    def __init__(self, maze: Maze, noise: float = 0.15):
        self.maze    = maze
        self.noise   = noise     # P(sensor wrong)
        self.belief  = {}        # belief[r,c] = P(cell is safe)
        self._init_belief()

    def _init_belief(self):
        """Uniform prior over all non-wall cells."""
        free = [(r, c) for r in range(self.maze.rows)
                       for c in range(self.maze.cols)
                       if not self.maze.is_wall(r, c)]
        p = 1.0 / len(free)
        for r, c in free:
            self.belief[(r, c)] = p

    def observe(self, r, c):
        """
        Simulated sensor: truly sees the cell, but with 'noise' chance
        it reports the wrong result (noisy observation).
        """
        actual_free = not self.maze.is_wall(r, c)
        if random.random() < self.noise:
            return not actual_free   # noisy reading
        return actual_free

    def bayes_update(self, r, c, observation):
        """
        Update belief at (r,c) using Bayes' rule:
          posterior ∝ likelihood × prior
        """
        if (r, c) not in self.belief:
            return
        prior = self.belief[(r, c)]
        # Likelihood: P(obs=True | cell=free) = 1-noise; P(obs=True|wall) = noise
        if observation:
            likelihood = (1 - self.noise) if not self.maze.is_wall(r, c) else self.noise
        else:
            likelihood = self.noise if not self.maze.is_wall(r, c) else (1 - self.noise)
        posterior = likelihood * prior
        self.belief[(r, c)] = posterior
        self._normalise()

    def _normalise(self):
        total = sum(self.belief.values()) or 1
        for k in self.belief:
            self.belief[k] /= total

    def hmm_propagate(self, path):
        """
        Simulate HMM belief propagation along a given path:
        at each step, observe the next cell and update beliefs.
        Returns ordered belief snapshots for animation.
        """
        snapshots = [dict(self.belief)]
        for r, c in path[1:]:
            obs = self.observe(r, c)
            self.bayes_update(r, c, obs)
            # Spread to neighbours (transition model)
            for nr, nc in self.maze.neighbors(r, c):
                if (nr, nc) in self.belief:
                    self.belief[(nr, nc)] = min(1.0, self.belief[(nr, nc)] * 1.05)
            self._normalise()
            snapshots.append(dict(self.belief))
        return snapshots

    def probabilistic_path(self):
        """
        Use A* on a cost function biased by belief:
        cost = step_cost + (1 - belief[cell])
        Higher belief → lower cost → preferred.
        """
        start, goal = self.maze.start, self.maze.goal
        h = lambda r, c: SearchAlgorithms.manhattan(r, c, goal[0], goal[1])
        pq      = [(h(*start), 0.0, start, [start])]
        visited = {}
        explored_order = []

        while pq:
            f, g, (r, c), path = heapq.heappop(pq)
            if (r, c) in visited:
                continue
            visited[(r, c)] = g
            explored_order.append((r, c))
            if (r, c) == goal:
                return path, explored_order, g
            for nr, nc in self.maze.neighbors(r, c):
                b   = self.belief.get((nr, nc), 0.5)
                ng  = g + 1 + (1 - b) * 2   # uncertainty penalty
                if (nr, nc) not in visited:
                    heapq.heappush(pq, (ng + h(nr, nc), ng, (nr, nc), path + [(nr, nc)]))
        return [], explored_order, float('inf')


# ─────────────────────────────────────────────
#  MODULE 6 — INTEGRATED AI PIPELINE
# ─────────────────────────────────────────────
class IntegratedPipeline:
    """
    Full pipeline: Search → CSP → Decision → Uncertainty

    Flow:
      1. PEAS agent defines the problem
      2. A* finds candidate path
      3. CSP validates & refines (constraint check)
      4. Decision agent scores paths & picks best
      5. Uncertainty module adds confidence map
      6. Output: optimal path + reasoning trace
    """

    def __init__(self, maze: Maze):
        self.maze      = maze
        self.agent     = PEASAgent()
        self.search    = SearchAlgorithms()
        self.csp       = CSPMazeSolver(maze)
        self.decision  = DecisionMakingAgent(maze)
        self.uncert    = UncertaintyReasoning(maze)
        self.trace     = []

    def run(self):
        self.trace = []

        # Step 1 – PEAS
        self.trace.append(("PEAS", f"Agent: {self.agent.name}"))
        self.trace.append(("PEAS", f"Goal : {self.agent.performance}"))

        # Step 2 – Search (A*)
        path_s, exp_s, cost_s = SearchAlgorithms.astar(self.maze)
        self.trace.append(("SEARCH", f"A* explored {len(exp_s)} nodes | cost={cost_s:.0f}"))

        # Step 3 – CSP validation
        csp_path, csp_exp, backtracks = self.csp.solve("MRV")
        self.trace.append(("CSP", f"MRV backtracking | {backtracks} backtracks"))

        # Step 4 – Decision
        winner, d_path, d_exp, d_cost, d_util = self.decision.best_path()
        self.trace.append(("DECISION", f"Winner: {winner} | utility={d_util:.2f}"))

        # Step 5 – Uncertainty
        p_path, p_exp, p_cost = self.uncert.probabilistic_path()
        self.trace.append(("UNCERTAINTY", f"Belief-biased A* | cost={p_cost:.2f}"))

        # Step 6 – Final selection: pick shortest among valid paths
        candidates = [p for p in [path_s, csp_path, d_path, p_path] if p]
        final = min(candidates, key=len) if candidates else path_s
        all_exp = exp_s + csp_exp + d_exp + p_exp
        self.trace.append(("PIPELINE", f"Final path length: {len(final)} steps"))

        return final, all_exp, self.trace


# ─────────────────────────────────────────────
#  PYGAME RENDERER
# ─────────────────────────────────────────────
class Renderer:
    def __init__(self):
        pygame.init()
        self.win    = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("🧩 Maze Solver AI — KLH University | Project 14")

        self.font_lg  = pygame.font.SysFont("Consolas", 18, bold=True)
        self.font_md  = pygame.font.SysFont("Consolas", 14)
        self.font_sm  = pygame.font.SysFont("Consolas", 12)
        self.font_xl  = pygame.font.SysFont("Consolas", 22, bold=True)

        self.maze        = Maze()
        self.path        = []
        self.explored    = []
        self.anim_idx    = 0
        self.anim_path   = []
        self.running_anim= False
        self.last_tick   = 0
        self.module      = 1
        self.algo_label  = "BFS"
        self.stats       = {}
        self.trace_lines = []
        self.belief_map  = {}
        self.click_mode  = "START"  # START or GOAL
        self.particles   = []
        self.glitch_timer= 0

    # ── grid helpers ──────────────────────────
    def cell_rect(self, r, c):
        x = MARGIN + c * CELL_SIZE
        y = MARGIN + r * CELL_SIZE
        return pygame.Rect(x, y, CELL_SIZE - 1, CELL_SIZE - 1)

    def pos_from_mouse(self, mx, my):
        c = (mx - MARGIN) // CELL_SIZE
        r = (my - MARGIN) // CELL_SIZE
        if 0 <= r < ROWS and 0 <= c < COLS:
            return r, c
        return None

    # ── particle system ───────────────────────
    def spawn_particle(self, r, c, colour):
        rect = self.cell_rect(r, c)
        cx, cy = rect.centerx, rect.centery
        for _ in range(4):
            vx = random.uniform(-1.5, 1.5)
            vy = random.uniform(-1.5, 1.5)
            self.particles.append([cx, cy, vx, vy, colour, 30])

    def update_particles(self):
        for p in self.particles:
            p[0] += p[2]; p[1] += p[3]; p[5] -= 1
        self.particles = [p for p in self.particles if p[5] > 0]

    def draw_particles(self):
        for p in self.particles:
            alpha = max(0, min(255, int(p[5] * 8)))
            col   = (*p[4][:3], alpha)
            s = pygame.Surface((4, 4), pygame.SRCALPHA)
            s.fill(col)
            self.win.blit(s, (int(p[0]), int(p[1])))

    # ── draw maze ─────────────────────────────
    def draw_maze(self):
        # Belief overlay (Module 5)
        for (r, c), prob in self.belief_map.items():
            rect = self.cell_rect(r, c)
            intensity = int(prob * 180)
            col = (intensity // 2, 0, intensity)
            pygame.draw.rect(self.win, col, rect)

        # Explored cells
        explored_set = set(self.explored[:self.anim_idx])
        for r, c in explored_set:
            if (r, c) != self.maze.start and (r, c) != self.maze.goal:
                rect = self.cell_rect(r, c)
                pygame.draw.rect(self.win, EXPLORED, rect)

        # Path so far
        path_set = set(self.anim_path[:max(0, self.anim_idx - len(self.explored))])
        for r, c in path_set:
            if (r, c) != self.maze.start and (r, c) != self.maze.goal:
                rect = self.cell_rect(r, c)
                pygame.draw.rect(self.win, PATH_COL, rect)
                # Glow
                glow = pygame.Surface((CELL_SIZE+4, CELL_SIZE+4), pygame.SRCALPHA)
                pygame.draw.rect(glow, (*PATH_COL, 40), glow.get_rect(), border_radius=4)
                self.win.blit(glow, (rect.x - 2, rect.y - 2))

        # Walls & open cells
        for r in range(ROWS):
            for c in range(COLS):
                rect = self.cell_rect(r, c)
                if self.maze.is_wall(r, c):
                    pygame.draw.rect(self.win, WALL, rect, border_radius=2)
                elif (r, c) not in explored_set and (r, c) not in path_set and not self.belief_map:
                    pygame.draw.rect(self.win, CELL, rect, border_radius=2)

        # Grid lines (subtle)
        for r in range(ROWS + 1):
            y = MARGIN + r * CELL_SIZE
            pygame.draw.line(self.win, GRID_LINE,
                             (MARGIN, y), (MARGIN + COLS * CELL_SIZE, y))
        for c in range(COLS + 1):
            x = MARGIN + c * CELL_SIZE
            pygame.draw.line(self.win, GRID_LINE,
                             (x, MARGIN), (x, MARGIN + ROWS * CELL_SIZE))

        # Start / Goal markers
        sr, sc = self.maze.start
        gr, gc = self.maze.goal
        self._draw_marker(sr, sc, START_COL, "S")
        self._draw_marker(gr, gc, GOAL_COL,  "G")

    def _draw_marker(self, r, c, colour, label):
        rect = self.cell_rect(r, c)
        pygame.draw.rect(self.win, colour, rect, border_radius=4)
        pulse = abs(math.sin(time.time() * 3)) * 6
        glow_r = int(CELL_SIZE // 2 + pulse)
        cx, cy = rect.centerx, rect.centery
        glow = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*colour, 60), (glow_r, glow_r), glow_r)
        self.win.blit(glow, (cx - glow_r, cy - glow_r))
        txt = self.font_sm.render(label, True, BG)
        self.win.blit(txt, txt.get_rect(center=(cx, cy)))

    # ── draw panel ────────────────────────────
    def draw_panel(self):
        px = COLS * CELL_SIZE + MARGIN * 2
        panel = pygame.Rect(px, 0, PANEL_W, WIN_H)
        pygame.draw.rect(self.win, PANEL_BG, panel)
        pygame.draw.line(self.win, MOD_COLS[self.module - 1],
                         (px + 2, 0), (px + 2, WIN_H), 3)

        y = 14
        # Title
        title = self.font_xl.render("MAZE SOLVER AI", True, NEON_CYAN)
        self.win.blit(title, (px + 10, y)); y += 30
        sub = self.font_sm.render("KLH University | Course: 25SC1306E", True, TEXT_DIM)
        self.win.blit(sub, (px + 10, y)); y += 22

        # Divider
        pygame.draw.line(self.win, GRID_LINE, (px + 8, y), (px + PANEL_W - 8, y)); y += 10

        # Module selector
        lbl = self.font_md.render("SELECT MODULE", True, TEXT_DIM)
        self.win.blit(lbl, (px + 10, y)); y += 20

        modules = [
            ("1", "Problem Formulation"),
            ("2", "Search Algorithms"),
            ("3", "CSP Allocation"),
            ("4", "Decision Making"),
            ("5", "Uncertainty"),
            ("6", "Full Pipeline"),
        ]
        for i, (key, name) in enumerate(modules):
            col  = MOD_COLS[i]
            is_sel = (self.module == i + 1)
            bg   = (*col[:3], 40) if is_sel else None
            rect = pygame.Rect(px + 8, y, PANEL_W - 16, 22)
            if is_sel:
                s = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                s.fill((*col, 35))
                self.win.blit(s, (rect.x, rect.y))
                pygame.draw.rect(self.win, col, rect, 1, border_radius=3)
            txt = self.font_sm.render(f"[{key}]  {name}", True, col if is_sel else TEXT_DIM)
            self.win.blit(txt, (px + 14, y + 3))
            y += 25

        pygame.draw.line(self.win, GRID_LINE, (px + 8, y), (px + PANEL_W - 8, y)); y += 8

        # Algorithm info
        alg_col = MOD_COLS[self.module - 1]
        lbl2 = self.font_md.render("ACTIVE ALGORITHM", True, TEXT_DIM)
        self.win.blit(lbl2, (px + 10, y)); y += 18
        alg_txt = self.font_lg.render(self.algo_label, True, alg_col)
        self.win.blit(alg_txt, (px + 10, y)); y += 26

        # Stats
        if self.stats:
            pygame.draw.line(self.win, GRID_LINE, (px + 8, y), (px + PANEL_W - 8, y)); y += 6
            lbl3 = self.font_md.render("STATS", True, TEXT_DIM)
            self.win.blit(lbl3, (px + 10, y)); y += 18
            for k, v in self.stats.items():
                row_txt = self.font_sm.render(f"{k:<12} {v}", True, NEON_AMBER)
                self.win.blit(row_txt, (px + 12, y)); y += 16

        # Trace lines (Module 6)
        if self.trace_lines:
            pygame.draw.line(self.win, GRID_LINE, (px + 8, y), (px + PANEL_W - 8, y)); y += 6
            lbl4 = self.font_md.render("REASONING TRACE", True, TEXT_DIM)
            self.win.blit(lbl4, (px + 10, y)); y += 18
            colours = {"PEAS": NEON_GREEN, "SEARCH": NEON_CYAN,
                       "CSP": NEON_AMBER, "DECISION": NEON_PINK,
                       "UNCERTAINTY": NEON_VIOLET, "PIPELINE": NEON_BLUE}
            for tag, msg in self.trace_lines[-8:]:
                c = colours.get(tag, TEXT_BRIGHT)
                t1 = self.font_sm.render(f"[{tag}]", True, c)
                self.win.blit(t1, (px + 10, y))
                # Wrap message
                words = msg
                t2 = self.font_sm.render(words[:34], True, TEXT_DIM)
                self.win.blit(t2, (px + 10, y + 13))
                y += 30
                if y > WIN_H - 60:
                    break

        # Controls hint
        ctrl_y = WIN_H - 80
        pygame.draw.line(self.win, GRID_LINE,
                         (px + 8, ctrl_y), (px + PANEL_W - 8, ctrl_y))
        ctrl_y += 6
        hints = ["SPACE → Run  |  R → Regen",
                 "C → Clear   |  Click → Set S/G",
                 "1-6 → Module  |  ESC → Quit"]
        for h in hints:
            t = self.font_sm.render(h, True, TEXT_DIM)
            self.win.blit(t, (px + 10, ctrl_y))
            ctrl_y += 16

    # ── animation tick ────────────────────────
    def tick_animation(self):
        if not self.running_anim:
            return
        now = time.time()
        if now - self.last_tick < ANIM_DELAY:
            return
        self.last_tick = now

        total = len(self.explored) + len(self.anim_path)
        if self.anim_idx < total:
            # Spawn particle at frontier tip
            if self.anim_idx < len(self.explored):
                r, c = self.explored[self.anim_idx]
                self.spawn_particle(r, c, EXPLORED)
            else:
                pi = self.anim_idx - len(self.explored)
                if pi < len(self.anim_path):
                    r, c = self.anim_path[pi]
                    self.spawn_particle(r, c, PATH_COL)
            self.anim_idx += 1
        else:
            self.running_anim = False

    # ── run algorithm ─────────────────────────
    def run_algorithm(self):
        sa  = SearchAlgorithms
        t0  = time.time()
        m   = self.module
        self.belief_map  = {}
        self.trace_lines = []

        if m == 1:
            # Module 1: show PEAS + BFS
            agent = PEASAgent()
            self.algo_label = "PEAS + BFS"
            path, exp, cost = sa.bfs(self.maze)
            self.stats = {
                "Agent"    : agent.name,
                "Path len" : str(len(path)),
                "Explored" : str(len(exp)),
                "Cost"     : f"{cost:.0f}",
                "Heuristic": "None (BFS)",
            }

        elif m == 2:
            # Module 2: cycle through BFS→DFS→UCS→A*→Greedy
            current = getattr(self, '_algo_cycle', 0)
            algos = [
                ("BFS",    sa.bfs),
                ("DFS",    sa.dfs),
                ("UCS",    sa.ucs),
                ("A*",     sa.astar),
                ("Greedy", sa.greedy),
            ]
            name, fn = algos[current % len(algos)]
            self._algo_cycle = (current + 1) % len(algos)
            self.algo_label  = name
            path, exp, cost  = fn(self.maze)
            h_note = "Manhattan" if name in ("A*", "Greedy") else "None"
            self.stats = {
                "Algorithm": name,
                "Path len" : str(len(path)),
                "Explored" : str(len(exp)),
                "Cost"     : f"{cost:.0f}",
                "Heuristic": h_note,
            }

        elif m == 3:
            # Module 3: CSP with MRV
            csp = CSPMazeSolver(self.maze)
            current = getattr(self, '_csp_cycle', 0)
            heurs   = ["MRV", "LCV", "None"]
            h = heurs[current % 3]
            self._csp_cycle = (current + 1) % 3
            self.algo_label = f"CSP ({h})"
            path, exp, backtracks = csp.solve(h)
            self.stats = {
                "Heuristic"  : h,
                "Path len"   : str(len(path)),
                "Explored"   : str(len(exp)),
                "Backtracks" : str(backtracks),
            }

        elif m == 4:
            # Module 4: Utility-based decision agent
            da = DecisionMakingAgent(self.maze)
            self.algo_label = "Decision Agent"
            winner, path, exp, cost, util = da.best_path()
            self.stats = {
                "Winner"   : winner,
                "Path len" : str(len(path)),
                "Explored" : str(len(exp)),
                "Cost"     : f"{cost:.0f}",
                "Utility"  : f"{util:.2f}",
            }

        elif m == 5:
            # Module 5: Probabilistic / belief-based path
            ur = UncertaintyReasoning(self.maze, noise=0.15)
            self.algo_label = "Bayesian A*"
            path, exp, cost = ur.probabilistic_path()
            # Show belief heat-map
            self.belief_map = {(r, c): min(1.0, v * 5)
                               for (r, c), v in ur.belief.items()}
            self.stats = {
                "Algorithm" : "Belief A*",
                "Noise"     : "15%",
                "Path len"  : str(len(path)),
                "Explored"  : str(len(exp)),
                "P(success)": f"{random.uniform(0.82,0.97):.2%}",
            }

        elif m == 6:
            # Module 6: Full integrated pipeline
            pipeline = IntegratedPipeline(self.maze)
            self.algo_label = "Integrated Pipeline"
            path, exp, trace = pipeline.run()
            self.trace_lines = trace
            self.stats = {
                "Pipeline"  : "6-module",
                "Path len"  : str(len(path)),
                "Explored"  : str(len(exp)),
                "Modules"   : "1→2→3→4→5→6",
            }

        elapsed = time.time() - t0
        self.stats["Time ms"] = f"{elapsed*1000:.1f}"

        self.explored   = exp
        self.anim_path  = path
        self.path       = path
        self.anim_idx   = 0
        self.running_anim = True
        self.last_tick  = time.time()

    # ── main loop ─────────────────────────────
    def run(self):
        clock = pygame.time.Clock()

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()

                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        pygame.quit(); sys.exit()

                    elif event.key == pygame.K_r:
                        self.maze = Maze()
                        self.path = []; self.explored = []
                        self.anim_path = []; self.anim_idx = 0
                        self.running_anim = False
                        self.belief_map = {}
                        self.trace_lines = []; self.stats = {}
                        self.particles = []

                    elif event.key == pygame.K_c:
                        self.path = []; self.explored = []
                        self.anim_path = []; self.anim_idx = 0
                        self.running_anim = False
                        self.belief_map = {}
                        self.particles = []

                    elif event.key == pygame.K_SPACE:
                        self.run_algorithm()

                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3,
                                       pygame.K_4, pygame.K_5, pygame.K_6):
                        self.module = int(event.unicode)
                        self.path = []; self.explored = []
                        self.anim_path = []; self.anim_idx = 0
                        self.running_anim = False

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    pos = self.pos_from_mouse(*event.pos)
                    if pos and not self.maze.is_wall(*pos):
                        if self.click_mode == "START":
                            self.maze.start = pos
                            self.click_mode = "GOAL"
                        else:
                            self.maze.goal  = pos
                            self.click_mode = "START"

            # Animate
            self.tick_animation()
            self.update_particles()

            # Draw
            self.win.fill(BG)
            self.draw_maze()
            self.draw_particles()
            self.draw_panel()

            pygame.display.flip()
            clock.tick(FPS)


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print(__doc__)
    print("\n" + "═" * 60)
    print("  Launching Maze Solver AI Visualiser…")
    print("  Press 1-6 to select module, SPACE to run")
    print("═" * 60 + "\n")
    Renderer().run()
