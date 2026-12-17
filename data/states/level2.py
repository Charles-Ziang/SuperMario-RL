"""World 1-2 Underground level built dynamically from JSON config and tile_set.png."""

from __future__ import annotations

import json
from pathlib import Path

import pygame as pg

from .. import constants as c, setup
from ..components import bricks, checkpoint, coin_box, collider, enemies, flagpole
from .level1 import Level1


LEVEL2_CONFIG_PATH = Path(__file__).resolve().parents[1] / "levels" / "level2.json"


class Level2(Level1):
    """Data-driven World 1-2 underground level inheriting Level1 physics and state machine."""

    level_name = c.LEVEL2

    def __init__(self, config_path: str | Path | None = None):
        super().__init__()
        self.config_path = Path(config_path) if config_path else LEVEL2_CONFIG_PATH
        self.level_config = self._load_config()
        self.flagpole_x = int(self.level_config["flagpole_x"])
        self.castle_x = int(self.level_config["castle_x"])
        self.castle_flag_x = self.castle_x + 88

    def _load_config(self) -> dict:
        with self.config_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def reset_level(self, current_time, persist):
        persist[c.CURRENT_LEVEL] = c.LEVEL2
        super().reset_level(current_time, persist)

    def setup_background(self):
        cfg = self.level_config
        self.flagpole_x = int(cfg["flagpole_x"])
        self.castle_x = int(cfg["castle_x"])
        self.castle_flag_x = self.castle_x + 88
        size = (int(cfg["level_width"]), int(cfg["level_height"]))
        self.level_rect = pg.Rect((0, 0), size)
        self.viewport = setup.SCREEN.get_rect(bottom=self.level_rect.bottom)
        self.viewport.x = self.game_info[c.CAMERA_START_X]

    def _tile(self, x: int, y: int, w: int, h: int, scale_to: tuple[int, int]) -> pg.Surface:
        sheet = setup.GFX["tile_set"]
        sub = pg.Surface((w, h)).convert()
        sub.blit(sheet, (0, 0), (x, y, w, h))
        sub.set_colorkey(c.BLACK)
        return pg.transform.scale(sub, scale_to)

    def _build_background_surface(self) -> pg.Surface:
        cfg = self.level_config
        bg = pg.Surface(self.level_rect.size).convert()
        bg.fill(tuple(cfg.get("sky_color", [12, 18, 38])))

        tile_size = 43
        ground_tile = self._tile(0, 32, 16, 16, (tile_size, tile_size))
        ceil_tile = self._tile(16, 32, 16, 16, (tile_size, tile_size))
        step_tile = self._tile(0, 48, 16, 16, (tile_size, tile_size))
        pipe_top = self._tile(0, 128, 32, 16, (83, 43))
        pipe_body = self._tile(0, 144, 32, 16, (83, 43))

        # Underground ceiling band
        ceiling_y = int(cfg.get("ceiling_y", 80))
        ceiling_end_x = int(cfg.get("ceiling_end_x", 6120))
        for cx in range(0, ceiling_end_x, tile_size):
            bg.blit(ceil_tile, (cx, ceiling_y))

        # Ground segments
        for seg in cfg["grounds"]:
            x0, w = int(seg["x"]), int(seg["w"])
            for gx in range(x0, x0 + w, tile_size):
                draw_w = min(tile_size, x0 + w - gx)
                for gy in range(c.GROUND_HEIGHT, self.level_rect.h, tile_size):
                    bg.blit(ground_tile, (gx, gy), pg.Rect(0, 0, draw_w, tile_size))

        # Steps / staircase blocks
        for st in cfg["steps"]:
            x0, y0, w, h = int(st["x"]), int(st["y"]), int(st["w"]), int(st["h"])
            for sy in range(y0, y0 + h, tile_size):
                bg.blit(step_tile, (x0, sy))

        # Pipes
        for pipe in cfg["pipes"]:
            px, py, ph = int(pipe["x"]), int(pipe["y"]), int(pipe["h"])
            bg.blit(pipe_top, (px, py))
            for by in range(py + 43, py + ph, 43):
                clip_h = min(43, py + ph - by)
                bg.blit(pipe_body, (px, by), pg.Rect(0, 0, 83, clip_h))

        # Castle at level end
        cx = self.castle_x
        base_y = c.GROUND_HEIGHT
        pg.draw.rect(bg, (164, 92, 56), pg.Rect(cx, base_y - 160, 176, 160))
        pg.draw.rect(bg, (132, 68, 38), pg.Rect(cx + 30, base_y - 230, 116, 70))
        for bx in range(cx, cx + 176, 36):
            pg.draw.rect(bg, (164, 92, 56), pg.Rect(bx, base_y - 178, 22, 18))
        for bx in range(cx + 30, cx + 146, 28):
            pg.draw.rect(bg, (132, 68, 38), pg.Rect(bx, base_y - 246, 18, 16))
        pg.draw.rect(bg, (12, 14, 24), pg.Rect(cx + 66, base_y - 76, 44, 76), border_top_left_radius=20, border_top_right_radius=20)
        pg.draw.rect(bg, (12, 14, 24), pg.Rect(cx + 52, base_y - 210, 22, 32))
        pg.draw.rect(bg, (12, 14, 24), pg.Rect(cx + 102, base_y - 210, 22, 32))
        return bg

    def setup_ground(self):
        self.ground_group = pg.sprite.Group(
            *(
                collider.Collider(int(seg["x"]), c.GROUND_HEIGHT, int(seg["w"]), 62)
                for seg in self.level_config["grounds"]
            )
        )

    def setup_pipes(self):
        self.pipe_group = pg.sprite.Group(
            *(
                collider.Collider(int(p["x"]), int(p["y"]), int(p["w"]), int(p["h"]))
                for p in self.level_config["pipes"]
            )
        )

    def setup_steps(self):
        self.step_group = pg.sprite.Group(
            *(
                collider.Collider(int(s["x"]), int(s["y"]), int(s["w"]), int(s["h"]))
                for s in self.level_config["steps"]
            )
        )

    def setup_bricks(self):
        self.coin_group = pg.sprite.Group()
        self.powerup_group = pg.sprite.Group()
        self.brick_pieces_group = pg.sprite.Group()
        items = []
        for slot_id, spec in enumerate(self.level_config["bricks"]):
            contents = spec.get("contents")
            group = None
            if contents == c.SIXCOINS:
                group = self.coin_group
            elif contents == c.STAR:
                group = self.powerup_group
            item = bricks.Brick(int(spec["x"]), int(spec["y"]), contents, group, underground=True)
            item.slot_id = slot_id
            items.append(item)
        self.brick_group = pg.sprite.Group(*items)

    def setup_coin_boxes(self):
        items = []
        for slot_id, spec in enumerate(self.level_config["coin_boxes"]):
            contents = spec.get("contents", c.COIN)
            group = self.coin_group if contents == c.COIN else self.powerup_group
            item = coin_box.Coin_box(int(spec["x"]), int(spec["y"]), contents, group)
            item.slot_id = slot_id
            items.append(item)
        self.coin_box_group = pg.sprite.Group(*items)

    def setup_flag_pole(self):
        fx = self.flagpole_x
        self.flag = flagpole.Flag(fx, 100)
        poles = [flagpole.Pole(fx + 12, 97 + i * 40) for i in range(10)]
        finial = flagpole.Finial(fx + 14, 97)
        self.flag_pole_group = pg.sprite.Group(self.flag, finial, *poles)

    def setup_enemies(self):
        self.enemy_group_list = []
        for wave in self.level_config["enemy_waves"]:
            sprites = []
            for spec in wave["enemies"]:
                etype = spec.get("type", "goomba")
                if etype == "koopa":
                    sprites.append(enemies.Koopa())
                else:
                    sprites.append(enemies.Goomba())
            self.enemy_group_list.append(pg.sprite.Group(*sprites))
        self.enemy_group = pg.sprite.Group()
        self.shell_group = pg.sprite.Group()
        self.sprites_about_to_die_group = pg.sprite.Group()

    def setup_checkpoints(self):
        items = []
        for idx, wave in enumerate(self.level_config["enemy_waves"], start=1):
            items.append(checkpoint.Checkpoint(int(wave["checkpoint_x"]), str(idx)))
        items.append(checkpoint.Checkpoint(self.flagpole_x + 5, "11", 5, 6))
        items.append(checkpoint.Checkpoint(self.castle_x + 70, "12", 5, 6))
        self.check_point_group = pg.sprite.Group(*items)

    def end_game(self):
        """Show the run results after clearing World 1-2."""
        if self.flag_timer == 0:
            self.flag_timer = self.current_time
        elif (self.current_time - self.flag_timer) > 2000:
            self.set_game_info_values()
            self.run_history.clear(c.LEVEL2)
            self.persist[c.CURRENT_LEVEL] = c.LEVEL1
            self.persist[c.CAMERA_START_X] = 0
            self.next = c.RESULTS
            self.sound_manager.stop_music()
            self.done = True

    def blit_everything(self, surface):
        """Lazily render the tile-assembled underground background and all sprites."""
        if self.level is None:
            self.background = self._build_background_surface()
            self.level = pg.Surface(self.level_rect.size).convert()
        self.level.blit(self.background, self.viewport, self.viewport)
        if self.flag_score:
            self.flag_score.draw(self.level)
        self.powerup_group.draw(self.level)
        self.coin_group.draw(self.level)
        self.brick_group.draw(self.level)
        self.coin_box_group.draw(self.level)
        self.sprites_about_to_die_group.draw(self.level)
        self.shell_group.draw(self.level)
        self.brick_pieces_group.draw(self.level)
        self.flag_pole_group.draw(self.level)
        self.mario_and_enemy_group.draw(self.level)

        surface.blit(self.level, (0, 0), self.viewport)
        self.overhead_info_display.draw(surface)
        for score_item in self.moving_score_list:
            score_item.draw(surface)
