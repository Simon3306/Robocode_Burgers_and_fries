import math

import numpy as np

from robocode_tank_royale.bot_api.bot import Bot
from robocode_tank_royale.bot_api.events import (
    HitByBulletEvent, HitWallEvent, RoundEndedEvent, ScannedBotEvent,
)

CELLULE = 20.0
P_MOUVEMENT = 0.9
SIGMA_OBS = CELLULE
T_MAX = 100
MARGE_MUR = 18.0


def borner(mini, maxi, v):
    return max(mini, min(maxi, v))


def vitesse_balle(puissance):
    return 20.0 - 3.0 * puissance


def dans_terrain(p, largeur, hauteur):
    return (borner(MARGE_MUR, largeur - MARGE_MUR, p[0]),
            borner(MARGE_MUR, hauteur - MARGE_MUR, p[1]))


class Filtre:

    def __init__(self, largeur, hauteur):
        self.N = int(math.ceil(largeur / CELLULE))
        self.M = int(math.ceil(hauteur / CELLULE))
        self.I, self.J = np.indices((self.N, self.M))
        self.cx = (self.I + 0.5) * CELLULE
        self.cy = (self.J + 0.5) * CELLULE
        self.belief = np.full((self.N, self.M), 1.0 / (self.N * self.M))
        self.dernier_temps = None

    def _deplacer(self, belief, dx, dy):
        out = np.zeros_like(belief)
        fi, fj = math.floor(dx), math.floor(dy)
        ai, aj = dx - fi, dy - fj
        for oi, wi in ((fi, 1.0 - ai), (fi + 1, ai)):
            for oj, wj in ((fj, 1.0 - aj), (fj + 1, aj)):
                w = wi * wj
                if w <= 0.0:
                    continue
                di = np.clip(self.I + oi, 0, self.N - 1)
                dj = np.clip(self.J + oj, 0, self.M - 1)
                np.add.at(out, (di, dj), belief * w)
        return out

    def _transition(self, belief, dx, dy):
        return P_MOUVEMENT * self._deplacer(belief, dx, dy) + (1.0 - P_MOUVEMENT) * belief

    def observer(self, pos, vit_xy, temps):
        if self.dernier_temps is not None:
            dt = temps - self.dernier_temps
            if dt > 0:
                self.belief = self._transition(
                    self.belief, vit_xy[0] * dt / CELLULE, vit_xy[1] * dt / CELLULE)
        self.dernier_temps = temps

        d2 = (self.cx - pos[0]) ** 2 + (self.cy - pos[1]) ** 2
        vraisemblance = np.exp(-0.5 * d2 / (SIGMA_OBS ** 2))
        post = self.belief * vraisemblance + 1e-12
        self.belief = post / post.sum()

    def predire(self, vit_xy, T):
        b = self._transition(self.belief, vit_xy[0] * T / CELLULE, vit_xy[1] * T / CELLULE)
        i, j = np.unravel_index(b.argmax(), b.shape)
        i0, i1 = max(0, i - 1), min(self.N, i + 2)
        j0, j1 = max(0, j - 1), min(self.M, j + 2)
        w = b[i0:i1, j0:j1]
        s = w.sum()
        return (float((self.cx[i0:i1, j0:j1] * w).sum() / s),
                float((self.cy[i0:i1, j0:j1] * w).sum() / s))


class Targeting:
    def __init__(self):
        self.filtre = None
        self.dernier_scan = None

    def update(self, bot, enemy):
        if self.filtre is None:
            self.filtre = Filtre(bot.arena_width, bot.arena_height)

        cap = math.radians(enemy.direction)
        vit_xy = (enemy.speed * math.cos(cap), enemy.speed * math.sin(cap))

        if enemy.turn_number != self.dernier_scan:
            self.filtre.observer((enemy.x, enemy.y), vit_xy, enemy.turn_number)
            self.dernier_scan = enemy.turn_number

        dist = bot.distance_to(enemy.x, enemy.y)
        p = min(3.0, 400.0 / max(dist, 1.0))
        puissance = max(0.1, min(p, enemy.energy / 4.0, bot.energy / 5.0))
        vb = vitesse_balle(puissance)

        age = bot.turn_number - enemy.turn_number
        T = dist / vb + 1.0
        cible = (enemy.x, enemy.y)
        for _ in range(3):
            Ti = int(borner(1, T_MAX, round(T) + age))
            cible = dans_terrain(self.filtre.predire(vit_xy, Ti),
                                 bot.arena_width, bot.arena_height)
            T = bot.distance_to(*cible) / vb + 1.0

        aim = bot.gun_bearing_to(*cible)
        bot.set_turn_gun_left(aim)
        tolerance = max(2.0, math.degrees(math.atan(18.0 / max(dist, 1.0))))
        if bot.gun_heat == 0 and abs(aim) < tolerance and bot.energy > puissance:
            bot.set_fire(puissance)


class SharedBot(Bot):
    def __init__(self):
        super().__init__()
        self.targeting = Targeting()
        self.enemy = None

    def reset_movement(self):
        """Called at the start of each round."""

    def move(self, enemy):
        """Called every tick once the enemy has been seen. Use set_ methods only."""
        raise NotImplementedError

    def run(self):
        self.enemy = None
        self.targeting = Targeting()   
        self.damage_taken = 0.0
        self.wall_hits = 0
        self.reset_movement()
        self.adjust_gun_for_body_turn = True
        self.adjust_radar_for_body_turn = True
        self.adjust_radar_for_gun_turn = True

        while self.running:
            e = self.enemy
            if e is not None and self.turn_number - e.turn_number <= 2:
                self.set_turn_radar_left(2 * self.radar_bearing_to(e.x, e.y))
                self.targeting.update(self, e)
            else:
                self.set_turn_radar_left(360)
            if e is not None:
                self.move(e)
            self.go()

    def on_scanned_bot(self, e: ScannedBotEvent):
        self.enemy = e

    def on_hit_by_bullet(self, e: HitByBulletEvent):
        self.damage_taken += e.damage

    def on_hit_wall(self, e: HitWallEvent):
        self.wall_hits += 1

    def on_round_ended(self, e: RoundEndedEvent):
        print(f"round {e.round_number}: damage_taken={self.damage_taken:.1f} "
              f"wall_hits={self.wall_hits}")