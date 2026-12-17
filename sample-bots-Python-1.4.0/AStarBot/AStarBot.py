import heapq
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))

from robocode_tank_royale.bot_api.events import HitByBulletEvent, HitWallEvent, ScannedBotEvent
from targeting import SharedBot

CELL = 40
ENEMY_DANGER = 8.0
DANGER_RADIUS = 5.0
WALL_DANGER = 4.0
WALL_ZONE = 120
PREFERRED_RANGE = 350
ORBIT_STEP = 40
GOAL_MARGIN = 80
REPLAN_EVERY = 4

STEPS = [(dx, dy, math.hypot(dx, dy))
         for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def astar(start, goal, cost, cols, rows):
    """8-direction A*. cost(cell) is the extra danger (>= 0) of entering a cell."""
    def h(n):  # octile distance: never overestimates
        dx, dy = abs(n[0] - goal[0]), abs(n[1] - goal[1])
        return max(dx, dy) + 0.414 * min(dx, dy)

    heap = [(h(start), 0.0, start)]
    best = {start: 0.0}
    parent = {}
    while heap:
        _, g, node = heapq.heappop(heap)
        if node == goal:
            path = [node]
            while node in parent:
                node = parent[node]
                path.append(node)
            return path[::-1]
        if g > best[node]:
            continue
        for dx, dy, length in STEPS:
            nxt = (node[0] + dx, node[1] + dy)
            if not (0 <= nxt[0] < cols and 0 <= nxt[1] < rows):
                continue
            new_g = g + length * (1 + cost(nxt))
            if new_g < best.get(nxt, math.inf):
                best[nxt] = new_g
                parent[nxt] = node
                heapq.heappush(heap, (new_g + h(nxt), new_g, nxt))
    return None


class AStarBot(SharedBot):
    def reset_movement(self) -> None:
        self.cols = int(self.arena_width // CELL)
        self.rows = int(self.arena_height // CELL)
        self.orbit = random.choice((-1, 1))
        self.enemy_energy = None
        self.waypoint = None
        self.next_plan = 0

        self.wall_cost = {}
        for c in range(self.cols):
            for r in range(self.rows):
                x, y = self._centre((c, r))
                edge = min(x, y, self.arena_width - x, self.arena_height - y)
                self.wall_cost[(c, r)] = WALL_DANGER * max(0.0, 1 - edge / WALL_ZONE)

    def _cell(self, x, y):
        return (min(max(int(x // CELL), 0), self.cols - 1),
                min(max(int(y // CELL), 0), self.rows - 1))

    def _centre(self, cell):
        return ((cell[0] + 0.5) * CELL, (cell[1] + 0.5) * CELL)

    def _orbit_point(self, enemy, orbit):
        """A point further around the enemy, at the preferred range."""
        angle = math.atan2(self.y - enemy.y, self.x - enemy.x)
        angle += orbit * math.radians(ORBIT_STEP)
        x = enemy.x + PREFERRED_RANGE * math.cos(angle)
        y = enemy.y + PREFERRED_RANGE * math.sin(angle)
        return (min(max(x, GOAL_MARGIN), self.arena_width - GOAL_MARGIN),
                min(max(y, GOAL_MARGIN), self.arena_height - GOAL_MARGIN))

    def _plan(self, enemy):
        gx, gy = self._orbit_point(enemy, self.orbit)
        # If a wall pushes the goal into the enemy, go around the other way
        if math.hypot(gx - enemy.x, gy - enemy.y) < 0.6 * PREFERRED_RANGE:
            ox, oy = self._orbit_point(enemy, -self.orbit)
            if math.hypot(ox - enemy.x, oy - enemy.y) > math.hypot(gx - enemy.x, gy - enemy.y):
                self.orbit, gx, gy = -self.orbit, ox, oy

        ex, ey = enemy.x / CELL - 0.5, enemy.y / CELL - 0.5

        def cost(cell):
            d = math.hypot(cell[0] - ex, cell[1] - ey)
            near = max(0.0, 1 - d / DANGER_RADIUS)
            return self.wall_cost[cell] + ENEMY_DANGER * near

        path = astar(self._cell(self.x, self.y), self._cell(gx, gy), cost,
                     self.cols, self.rows)
        # Aim two cells ahead for smoother driving
        if path and len(path) > 2:
            self.waypoint = self._centre(path[2])
        else:
            self.waypoint = (gx, gy)

    def move(self, enemy) -> None:
        if self.turn_number >= self.next_plan:
            self._plan(enemy)
            self.next_plan = self.turn_number + REPLAN_EVERY

        bearing = self.bearing_to(*self.waypoint)
        distance = 100
        if abs(bearing) > 90:
            bearing -= 180 if bearing > 0 else -180
            distance = -100
        self.set_turn_left(bearing)
        self.set_forward(distance)

    def on_scanned_bot(self, e: ScannedBotEvent) -> None:
        super().on_scanned_bot(e)
        if self.enemy_energy is not None and 0.1 <= self.enemy_energy - e.energy <= 3:
            if random.random() < 0.5:
                self.orbit = -self.orbit
                self.next_plan = 0
        self.enemy_energy = e.energy

    def on_hit_by_bullet(self, e: HitByBulletEvent) -> None:
        super().on_hit_by_bullet(e)
        self.next_plan = 0

    def on_hit_wall(self, e: HitWallEvent) -> None:
        super().on_hit_wall(e)
        self.orbit = -self.orbit
        self.next_plan = 0


def main() -> None:
    AStarBot().start()


if __name__ == "__main__":
    main()