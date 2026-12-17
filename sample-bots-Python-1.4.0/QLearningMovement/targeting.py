from robocode_tank_royale.bot_api.bot import Bot
from robocode_tank_royale.bot_api.events import (
    HitByBulletEvent, HitWallEvent, RoundEndedEvent, ScannedBotEvent,
)
import math


class Targeting:
    def update(self, bot, enemy):
        distance = bot.distance_to(enemy.x, enemy.y)
        power = 2.0 if distance < 250 else 1.0
        t = distance / (20 - 3 * power)
        a = math.radians(enemy.direction)
        x = enemy.x + enemy.speed * t * math.cos(a)
        y = enemy.y + enemy.speed * t * math.sin(a)
        x = min(max(x, 18), bot.arena_width - 18)
        y = min(max(y, 18), bot.arena_height - 18)

        aim = bot.gun_bearing_to(x, y)
        bot.set_turn_gun_left(aim)
        if bot.gun_heat == 0 and abs(aim) < 5 and bot.energy > power:
            bot.set_fire(power)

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
