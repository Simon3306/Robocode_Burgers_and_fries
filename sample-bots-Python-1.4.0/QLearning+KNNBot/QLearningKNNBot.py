import math
import os
import random
import sys

import numpy as np

from robocode_tank_royale.bot_api.events import (
    DeathEvent, HitBotEvent, HitByBulletEvent,
    HitWallEvent, RoundEndedEvent, ScannedBotEvent,
)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from targeting import SharedBot

Q_FILE = os.path.join(HERE, "q_table.npy")
TRAINING = False

ACTIONS = [
    (100, 0),
    (-100, 0),
    (100, 45),
    (100, -45),
    (-100, 45),
    (-100, -45),
]
TICKS_PER_ACTION = 8


class QLearningMovementBot(SharedBot):
    def __init__(self):
        super().__init__()
        self.alpha = 0.1
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.98
        self.epsilon_min = 0.05

        self.shape = (4, 4, 3, 3, 2, len(ACTIONS))
        self.q_table = self._load_q_table()
        if not TRAINING:
            if not os.path.exists(Q_FILE):
                print("WARNING: no q_table.npy, movement is untrained")
            self.alpha = self.epsilon = self.epsilon_min = 0.0
        self._reset_round()

    def _load_q_table(self):
        if os.path.exists(Q_FILE):
            table = np.load(Q_FILE)
            if table.shape == self.shape:
                self.epsilon = 0.2
                return table
            if table.shape == self.shape[:4] + self.shape[5:]:
                self.epsilon = 0.2
                return np.repeat(np.expand_dims(table, 4), 2, axis=4)
            print("WARNING: q_table.npy has an unexpected shape, starting empty")
        return np.zeros(self.shape)

    def reset_movement(self):
        self._reset_round()

    def _reset_round(self):
        self.last_state = None
        self.last_action = None
        self.reward = 0.0
        self.total_reward = 0.0
        self.ticks_left = 0
        self.enemy_energy = None
        self.bullet_until = 0

    def _near_wall(self, distance):
        """Would a point `distance` units along our heading be at the wall?"""
        a = math.radians(self.direction)
        x = self.x + distance * math.cos(a)
        y = self.y + distance * math.sin(a)
        m = 30
        return not (m < x < self.arena_width - m and m < y < self.arena_height - m)

    def _get_state(self):
        e = self.enemy
        dist = self.distance_to(e.x, e.y)
        d = 0 if dist < 150 else 1 if dist < 350 else 2 if dist < 550 else 3

        b = self.bearing_to(e.x, e.y)
        if -45 <= b < 45:
            bearing = 0
        elif 45 <= b < 135:
            bearing = 1
        elif -135 <= b < -45:
            bearing = 2
        else:
            bearing = 3

        diff = self.energy - e.energy
        energy = 0 if diff < -20 else 2 if diff > 20 else 1

        wall = 1 if self._near_wall(100) else 2 if self._near_wall(-100) else 0
        fired = 1 if self.turn_number < self.bullet_until else 0
        return (d, bearing, energy, wall, fired)

    def _choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(len(ACTIONS))
        q = self.q_table[state]
        return int(random.choice(np.flatnonzero(q == q.max())))

    def _learn(self, new_state):
        """new_state is None when the round is over."""
        if self.last_state is None:
            return
        future = 0.0 if new_state is None else np.max(self.q_table[new_state])
        key = self.last_state + (self.last_action,)
        target = self.reward + self.gamma * future
        self.q_table[key] += self.alpha * (target - self.q_table[key])
        self.total_reward += self.reward
        self.reward = 0.0

    def move(self, enemy):
        if self.ticks_left <= 0 and self.turn_number - enemy.turn_number <= 2:
            state = self._get_state()
            self._learn(state)
            action = self._choose_action(state)
            self.last_state, self.last_action = state, action
            distance, turn = ACTIONS[action]
            self.set_forward(distance)
            self.set_turn_left(turn)
            self.ticks_left = TICKS_PER_ACTION
        self.ticks_left -= 1

    def on_scanned_bot(self, e: ScannedBotEvent):
        super().on_scanned_bot(e)
        # A small energy drop usually means the enemy fired
        if self.enemy_energy is not None:
            power = self.enemy_energy - e.energy
            if 0.1 <= power <= 3:
                flight = self.distance_to(e.x, e.y) / (20 - 3 * power)
                self.bullet_until = self.turn_number + int(flight)
                self.ticks_left = 0      # react now, not up to 8 ticks later
        self.enemy_energy = e.energy

    def on_hit_by_bullet(self, e: HitByBulletEvent):
        super().on_hit_by_bullet(e)
        self.reward -= e.damage

    def on_hit_wall(self, e: HitWallEvent):
        super().on_hit_wall(e)
        self.reward -= 3.0
        self.ticks_left = 0

    def on_hit_bot(self, e: HitBotEvent):
        self.reward -= 1.0
        self.ticks_left = 0

    def on_death(self, e: DeathEvent):
        self.reward -= 10.0

    def on_round_ended(self, e: RoundEndedEvent):
        super().on_round_ended(e)
        self._learn(None)
        self.last_state = None
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        if TRAINING:
            np.save(Q_FILE, self.q_table)
        print(f"round {e.round_number}: reward={self.total_reward:.1f} "
              f"epsilon={self.epsilon:.2f}")


def main():
    QLearningMovementBot().start()


if __name__ == "__main__":
    main()