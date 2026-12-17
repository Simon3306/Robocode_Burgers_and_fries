import math

import numpy as np

from robocode_tank_royale.bot_api.bot import Bot
from robocode_tank_royale.bot_api.events import (
    HitByBulletEvent, HitWallEvent, RoundEndedEvent, ScannedBotEvent,
)

MARGE_MUR = 18.0
LARGEUR_BOT = 36.0
CAPACITE = 200_000
MAX_PISTES = 100_000
T_MAX = 100
K_MIN, K_MAX = 5, 40
NB_CARAC = 7


def borner(mini, maxi, v):
    return max(mini, min(maxi, v))


def normaliser_relatif(a):
    return math.atan2(math.sin(a), math.cos(a))


def projeter(origine, angle, distance):
    return (origine[0] + math.cos(angle) * distance,
            origine[1] + math.sin(angle) * distance)


def vitesse_balle(puissance):
    return 20.0 - 3.0 * puissance


def distance_mur_devant(pos, cap, largeur, hauteur):
    dx, dy = math.cos(cap), math.sin(cap)
    t = float("inf")
    if dx > 1e-9:
        t = min(t, (largeur - pos[0]) / dx)
    elif dx < -1e-9:
        t = min(t, -pos[0] / dx)
    if dy > 1e-9:
        t = min(t, (hauteur - pos[1]) / dy)
    elif dy < -1e-9:
        t = min(t, -pos[1] / dy)
    return max(0.0, t)


def dans_terrain(p, largeur, hauteur):
    return (borner(MARGE_MUR, largeur - MARGE_MUR, p[0]),
            borner(MARGE_MUR, hauteur - MARGE_MUR, p[1]))


class BaseKNN:

    def __init__(self):
        self.feat = np.zeros((CAPACITE, NB_CARAC))
        self.piste = np.zeros(CAPACITE, dtype=np.int32)
        self.idx = np.zeros(CAPACITE, dtype=np.int32)
        self.n = 0
        self.pistes: list[list[tuple]] = []
        self.lon = np.zeros(MAX_PISTES, dtype=np.int32)

    def nouvelle_piste(self):
        self.pistes.append([])
        return len(self.pistes) - 1

    def ajouter(self, id_piste, carac, x, y):
        tr = self.pistes[id_piste]
        tr.append((x, y))
        self.lon[id_piste] = len(tr)
        if self.n < CAPACITE:
            self.feat[self.n] = carac
            self.piste[self.n] = id_piste
            self.idx[self.n] = len(tr) - 1
            self.n += 1

    def predire(self, carac, T, pos_ennemi):
        n = self.n
        if n == 0:
            return None
        valide = (self.idx[:n] + T) < self.lon[self.piste[:n]]
        cand = np.nonzero(valide)[0]
        if len(cand) < K_MIN:
            return None

        d = np.abs(self.feat[cand] - carac).sum(axis=1)
        k = min(len(cand), int(borner(K_MIN, K_MAX, math.sqrt(len(cand)))))
        sel = np.argpartition(d, k - 1)[:k] if k < len(cand) else np.arange(len(cand))

        pts = np.empty((len(sel), 2))
        for m, j in enumerate(cand[sel]):
            tr = self.pistes[self.piste[j]]
            i = self.idx[j]
            x0, y0 = tr[i]
            x1, y1 = tr[i + T]
            pts[m] = (pos_ennemi[0] + (x1 - x0), pos_ennemi[1] + (y1 - y0))

        poids = 1.0 / (1.0 + d[sel])
        dist = np.hypot(pts[:, None, 0] - pts[None, :, 0],
                        pts[:, None, 1] - pts[None, :, 1])
        score = (np.exp(-0.5 * (dist / (LARGEUR_BOT / 2)) ** 2) * poids[None, :]).sum(axis=1)
        b = int(np.argmax(score))
        proches = dist[b] < LARGEUR_BOT
        w = poids[proches]
        return (float((pts[proches, 0] * w).sum() / w.sum()),
                float((pts[proches, 1] * w).sum() / w.sum()))


BASE = BaseKNN()


class Targeting:

    def __init__(self):
        self.piste = None
        self.dernier_scan = None
        self.derniere_vit = 0.0
        self.dernier_cap = 0.0
        self.ticks_chg_vit = 0
        self.cible = None
        self.puissance = 1.0

    def _caracteristiques(self, dist, pos_ennemi, cap, vit, largeur, hauteur):
        vx = vit * math.cos(cap)
        vy = vit * math.sin(cap)
        accel = vit - self.derniere_vit
        dh = normaliser_relatif(cap - self.dernier_cap)
        if accel != 0:
            self.ticks_chg_vit = 0
        else:
            self.ticks_chg_vit += 1
        mur = distance_mur_devant(pos_ennemi, cap, largeur, hauteur)
        return np.array([
            borner(0, 1, dist / 800.0) * 2.0,
            borner(0, 1, (vx + 8.0) / 16.0) * 3.0,
            borner(0, 1, (vy + 8.0) / 16.0) * 3.0,
            borner(0, 1, (accel + 2.0) / 3.0) * 1.5,
            borner(0, 1, self.ticks_chg_vit / 20.0),
            borner(0, 1, mur / 400.0) * 2.0,
            borner(0, 1, (dh / math.radians(10.0) + 1.0) / 2.0) * 1.5,
        ])

    def _nouveau_scan(self, bot, e):
        """Apprend de ce scan et recalcule la cible (une fois par scan)."""
        largeur, hauteur = bot.arena_width, bot.arena_height
        pos_ennemi = (e.x, e.y)
        ma_pos = (bot.x, bot.y)
        cap_ennemi = math.radians(e.direction)
        dist = math.hypot(pos_ennemi[0] - ma_pos[0], pos_ennemi[1] - ma_pos[1])

        p = min(3.0, 400.0 / max(dist, 1.0))
        self.puissance = max(0.1, min(p, e.energy / 4.0, bot.energy / 5.0))
        vb = vitesse_balle(self.puissance)

        if (self.dernier_scan is None or e.turn_number - self.dernier_scan != 1
                or self.piste is None):
            self.piste = BASE.nouvelle_piste()
            self.derniere_vit = e.speed
            self.dernier_cap = cap_ennemi
            self.ticks_chg_vit = 0
        self.dernier_scan = e.turn_number

        carac = self._caracteristiques(dist, pos_ennemi, cap_ennemi, e.speed,
                                       largeur, hauteur)
        BASE.ajouter(self.piste, carac, e.x, e.y)
        self.derniere_vit = e.speed
        self.dernier_cap = cap_ennemi

        ma_pos_suiv = projeter(ma_pos, math.radians(bot.direction), bot.speed)
        cible = pos_ennemi
        T = dist / vb + 1.0
        for _ in range(3):
            Ti = int(borner(1, T_MAX, round(T)))
            pred = BASE.predire(carac, Ti, pos_ennemi)
            if pred is None:  
                pred = projeter(pos_ennemi, cap_ennemi, e.speed * T)
            cible = dans_terrain(pred, largeur, hauteur)
            T = math.hypot(cible[0] - ma_pos_suiv[0], cible[1] - ma_pos_suiv[1]) / vb + 1.0
        self.cible = cible

    def update(self, bot, enemy):
        if enemy.turn_number != self.dernier_scan:
            self._nouveau_scan(bot, enemy)
        if self.cible is None:
            return

        aim = bot.gun_bearing_to(*self.cible)
        bot.set_turn_gun_left(aim)
        dist = bot.distance_to(enemy.x, enemy.y)
        tolerance = max(2.0, math.degrees(math.atan(18.0 / max(dist, 1.0))))
        if (bot.gun_heat == 0 and abs(aim) < tolerance
                and bot.energy > self.puissance):
            bot.set_fire(self.puissance)


class SharedBot(Bot):
    def __init__(self):
        super().__init__()
        self.targeting = Targeting()
        self.enemy = None

    def reset_movement(self):
        """Called at the start of each round."""

    def move(self, enemy):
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