import math

import numpy as np

from robocode_tank_royale.bot_api import Bot
from robocode_tank_royale.bot_api.events import ScannedBotEvent

CELLULE = 20.0            
P_MOUVEMENT = 0.9         
SIGMA_OBS = CELLULE      
T_MAX = 100              
MARGE_MUR = 18.0

def borner(mini, maxi, v):
    return max(mini, min(maxi, v))


def normaliser_relatif(a):
    return math.atan2(math.sin(a), math.cos(a))


def projeter(origine, angle, distance):
    return (origine[0] + math.cos(angle) * distance,
            origine[1] + math.sin(angle) * distance)


def angle_absolu(origine, cible):
    return math.atan2(cible[1] - origine[1], cible[0] - origine[0])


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


class BayesBot(Bot):
    def __init__(self):
        super().__init__()
        self.filtre = None
        self.avant = -1              

    def run(self) -> None:
        self.filtre = Filtre(self.arena_width, self.arena_height)
        self.avant = -1
        self.adjust_gun_for_body_turn = True
        self.adjust_radar_for_body_turn = True
        self.adjust_radar_for_gun_turn = True
        self.set_turn_radar_left(float("inf"))
        while self.running:
            if self.distance_remaining == 0:
                self.avant = -self.avant
                self.set_forward(100 * self.avant)
            self.go()

    def on_scanned_bot(self, e: ScannedBotEvent) -> None:
        if self.filtre is None:
            return

        pos_ennemi = (e.x, e.y)
        ma_pos = (self.x, self.y)
        largeur, hauteur = self.arena_width, self.arena_height
        cap_ennemi = math.radians(e.direction)
        vit_xy = (e.speed * math.cos(cap_ennemi), e.speed * math.sin(cap_ennemi))

        self.filtre.observer(pos_ennemi, vit_xy, self.turn_number)

        
        dist = math.hypot(pos_ennemi[0] - ma_pos[0], pos_ennemi[1] - ma_pos[1])
        p = min(3.0, 400.0 / max(dist, 1.0))
        puissance = max(0.1, min(p, min(e.energy / 4.0, self.energy / 5.0)))
        vb = vitesse_balle(puissance)

        ma_pos_suiv = projeter(ma_pos, math.radians(self.direction), self.speed)
        cible = pos_ennemi
        T = dist / vb + 1.0
        for _ in range(3):
            Ti = int(borner(1, T_MAX, round(T)))
            cible = dans_terrain(self.filtre.predire(vit_xy, Ti), largeur, hauteur)
            T = math.hypot(cible[0] - ma_pos_suiv[0], cible[1] - ma_pos_suiv[1]) / vb + 1.0

        rotation = normaliser_relatif(
            angle_absolu(ma_pos_suiv, cible) - math.radians(self.gun_direction))
        self.set_turn_gun_left(math.degrees(rotation))
        if self.gun_heat == 0:
            self.set_fire(puissance)

        ang_radar = math.degrees(angle_absolu(ma_pos, pos_ennemi))
        err = self.normalize_relative_angle(ang_radar - self.radar_direction)
        marge = math.degrees(math.atan(36.0 / max(1.0, dist)))
        self.set_turn_radar_left(err + math.copysign(marge, err))


def main() -> None:
    BayesBot().start()


if __name__ == "__main__":
    main()