import math

import numpy as np

from robocode_tank_royale.bot_api import Bot
from robocode_tank_royale.bot_api.events import ScannedBotEvent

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


def angle_absolu(origine, cible):
    return math.atan2(cible[1] - origine[1], cible[0] - origine[0])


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
        dist = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
        score = (np.exp(-0.5 * (dist / (LARGEUR_BOT / 2)) ** 2) * poids[None, :]).sum(axis=1)
        b = int(np.argmax(score))
        proches = dist[b] < LARGEUR_BOT
        w = poids[proches]
        return (float((pts[proches, 0] * w).sum() / w.sum()),
                float((pts[proches, 1] * w).sum() / w.sum()))


BASE = BaseKNN()

class CiblageKNN:
    def __init__(self):
        self.piste = None
        self.dernier_temps = None
        self.derniere_vit = 0.0
        self.dernier_cap = 0.0
        self.ticks_chg_vit = 0

    def nouveau_round(self):
        self.piste = None
        self.dernier_temps = None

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

    def viser(self, *, temps, ma_pos, mon_cap, mon_vit, mon_energie, cap_canon,
              pos_ennemi, cap_ennemi, vit_ennemi, energie_ennemi,
              chaleur_canon, largeur, hauteur):
        
        dist = math.hypot(pos_ennemi[0] - ma_pos[0], pos_ennemi[1] - ma_pos[1])

        p = min(3.0, 400.0 / max(dist, 1.0))
        puissance = max(0.1, min(p, min(energie_ennemi / 4.0, mon_energie / 5.0)))
        vb = vitesse_balle(puissance)

        if self.dernier_temps is None or temps - self.dernier_temps != 1 or self.piste is None:
            self.piste = BASE.nouvelle_piste()
            self.derniere_vit = vit_ennemi
            self.dernier_cap = cap_ennemi
            self.ticks_chg_vit = 0
        self.dernier_temps = temps

        carac = self._caracteristiques(dist, pos_ennemi, cap_ennemi,
                                       vit_ennemi, largeur, hauteur)
        BASE.ajouter(self.piste, carac, pos_ennemi[0], pos_ennemi[1])
        self.derniere_vit = vit_ennemi
        self.dernier_cap = cap_ennemi

        ma_pos_suiv = projeter(ma_pos, mon_cap, mon_vit)
        cible = pos_ennemi
        T = dist / vb + 1.0
        for _ in range(3):
            Ti = int(borner(1, T_MAX, round(T)))
            pred = BASE.predire(carac, Ti, pos_ennemi)
            if pred is None:  
                pred = projeter(pos_ennemi, cap_ennemi, vit_ennemi * T)
            cible = dans_terrain(pred, largeur, hauteur)
            T = math.hypot(cible[0] - ma_pos_suiv[0], cible[1] - ma_pos_suiv[1]) / vb + 1.0

        rotation = normaliser_relatif(angle_absolu(ma_pos_suiv, cible) - cap_canon)
        peut_tirer = chaleur_canon == 0
        return rotation, puissance, peut_tirer, cible


class KNNbot(Bot):
    def __init__(self):
        super().__init__()
        self.ciblage = CiblageKNN()
        self.avant = -1              

    def run(self) -> None:
        self.ciblage.nouveau_round()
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
        pos_ennemi = (e.x, e.y)
        ma_pos = (self.x, self.y)

        rotation, puissance, peut_tirer, _ = self.ciblage.viser(
            temps=self.turn_number,
            ma_pos=ma_pos,
            mon_cap=math.radians(self.direction),
            mon_vit=self.speed,
            mon_energie=self.energy,
            cap_canon=math.radians(self.gun_direction),
            pos_ennemi=pos_ennemi,
            cap_ennemi=math.radians(e.direction),
            vit_ennemi=e.speed,
            energie_ennemi=e.energy,
            chaleur_canon=self.gun_heat,
            largeur=self.arena_width,
            hauteur=self.arena_height,
        )

        self.set_turn_gun_left(math.degrees(rotation))
        if peut_tirer:
            self.set_fire(puissance)
        ang_radar = math.degrees(angle_absolu(ma_pos, pos_ennemi))
        err = self.normalize_relative_angle(ang_radar - self.radar_direction)
        marge = math.degrees(math.atan(36.0 / max(1.0, math.hypot(pos_ennemi[0] - ma_pos[0], pos_ennemi[1] - ma_pos[1]))))
        self.set_turn_radar_left(err + math.copysign(marge, err))


def main() -> None:
    KNNbot().start()


if __name__ == "__main__":
    main()