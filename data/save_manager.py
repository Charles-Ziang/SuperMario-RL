"""Versioned JSON snapshots for Level1 and its three on-disk save slots."""

from datetime import datetime
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import isfinite
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pygame as pg

from . import constants as c
from .run_history import RunHistory


GAME_FIELDS = (c.SCORE, c.COIN_TOTAL, c.LIVES, c.TOP_SCORE, c.CAMERA_START_X)
LEVEL_STATES = (c.NOT_FROZEN, c.FROZEN, c.IN_CASTLE, c.FLAG_AND_FIREWORKS)
NEXT_STATES = (None, c.MAIN_MENU, c.LOAD_SCREEN, c.TIME_OUT, c.GAME_OVER, c.LEVEL1, c.LEVEL2, c.RESULTS)
VALID_LEVELS = (c.LEVEL1, c.LEVEL2)
HUD_STATES = (c.LEVEL, c.FAST_COUNT_DOWN, c.END_OF_LEVEL)
MARIO_STATES = (c.STAND, c.WALK, c.JUMP, c.FALL, c.FLAGPOLE, c.BOTTOM_OF_POLE,
                c.WALKING_TO_CASTLE, c.END_OF_LEVEL_FALL, c.DEATH_JUMP)
MARIO_FLAGS = ("facing_right", "allow_jump", "allow_fireball", "big", "fire",
               "crouching", "dead", "invincible", "hurt_invincible", "in_castle",
               "losing_invincibility", "in_transition_state")
MARIO_FORCES = ("x_vel", "y_vel", "max_x_vel", "max_y_vel", "x_accel", "jump_vel", "gravity")
MARIO_TIMERS = ("walking_timer", "invincible_animation_timer", "last_fireball_time",
                "hurt_invisible_timer", "flag_pole_timer", "death_timer")
BLOCK_STATES = (c.RESTING, c.BUMPED, c.OPENED)
ENEMY_STATES = (c.WALK, c.FALL, c.JUMPED_ON, c.SHELL_SLIDE, c.DEATH_JUMP)
CHECKPOINT_NAMES = {str(index) for index in range(1, 13)} | {"secret_mushroom"}


@lru_cache(maxsize=2)
def _default_flagpole_x(level_name):
    if level_name == c.LEVEL2:
        with (Path(__file__).parent / "levels" / "level2.json").open(encoding="utf-8") as config:
            return int(json.load(config)["flagpole_x"])
    return c.LEVEL1_FLAGPOLE_X


def _fields(obj, names):
    return {name: getattr(obj, name) for name in names}


def _apply(obj, record, names):
    for name in names:
        setattr(obj, name, record[name])


def _elapsed(now, start):
    return max(0, now - start)


def _optional_elapsed(now, start):
    return _elapsed(now, start) if start else None


def _timer_anchor(now, elapsed):
    # Several original state machines reserve zero for a timer that has not started.
    return 0 if elapsed is None else (now - elapsed or -1e-9)


def _sprite_record(sprite, now, fields, timers=()):
    return {"rect": list(sprite.rect), "frame_index": sprite.frame_index,
            **_fields(sprite, fields),
            **{name: _elapsed(now, getattr(sprite, name)) for name in timers}}


def _restore_sprite(sprite, record, now, fields, timers=()):
    _apply(sprite, record, fields)
    for name in timers:
        setattr(sprite, name, now - record[name])
    sprite.frame_index = record["frame_index"]
    sprite.image = sprite.frames[sprite.frame_index]
    sprite.rect = pg.Rect(record["rect"])
    return sprite


BLOCK_FIELDS = ("slot_id", "state", "contents", "rest_height", "y_vel")
BRICK_FIELDS = (*BLOCK_FIELDS, "coin_total", "powerup_in_box")
BOX_FIELDS = (*BLOCK_FIELDS, "first_half")
ENTITY_FIELDS = ("name", "state", "direction", "x_vel", "y_vel", "gravity")
ENEMY_TIMERS = ("animate_timer", "death_timer")
POWERUP_FIELDS = (*ENTITY_FIELDS, "box_height", "max_y_vel")
COIN_FIELDS = ("state", "y_vel", "initial_height")
PIECE_FIELDS = ("x_vel", "y_vel")
POWERUP_STATES = {
    c.MUSHROOM: ((c.REVEAL, c.SLIDE, c.FALL), 1),
    c.LIFE_MUSHROOM: ((c.REVEAL, c.SLIDE, c.FALL), 1),
    c.FIREFLOWER: ((c.REVEAL, c.RESTING), 4),
    c.STAR: ((c.REVEAL, c.BOUNCE), 4),
    c.FIREBALL: ((c.FLYING, c.BOUNCING, c.EXPLODING), 7),
}


def _entity_record(sprite, now):
    if sprite.name == c.FIREBALL:
        return _sprite_record(sprite, now, ENTITY_FIELDS, ("animation_timer",))
    if sprite.name in (c.GOOMBA, c.KOOPA):
        return _sprite_record(sprite, now, ENTITY_FIELDS, ENEMY_TIMERS)
    return _sprite_record(sprite, now, POWERUP_FIELDS, ("animate_timer",))


def _mario_record(player, now):
    record = {
        "x": player.rect.x, "bottom": player.rect.bottom, "state": player.state,
        "collision_size": list(player.rect.size),
        **_fields(player, (*MARIO_FLAGS, *MARIO_FORCES, "flag_pole_right",
                          "frame_index", "invincible_index", "fireball_count")),
        "invincible_elapsed": (_elapsed(now, player.invincible_start_timer)
                               if player.invincible else None),
        "hurt_elapsed": (_elapsed(now, player.hurt_invisible_timer2)
                         if player.hurt_invincible and player.hurt_invisible_timer2 else None),
        **{name: _optional_elapsed(now, getattr(player, name)) for name in MARIO_TIMERS},
    }
    for name in ("last_fireball_time", "invincible_animation_timer"):
        record[name] = _elapsed(now, getattr(player, name))
    forms = {c.SMALL_TO_BIG: (True, False), c.BIG_TO_FIRE: (True, True),
             c.BIG_TO_SMALL: (False, False)}
    if player.state in forms:
        record["big"], record["fire"] = forms[player.state]
        record.update(state=c.WALK if not player.y_vel else c.FALL, collision_size=None,
                      frame_index=0, crouching=False, in_transition_state=False)
    return record


def _score_record(item):
    return {**_fields(item, ("x", "y", "y_vel")), "display_y": item.digit_list[0].rect.y,
            "score": int(item.score_string)}


def _restore_score(record, flag_pole=False):
    from .components import score

    item = score.Score(record["x"], record["y"], record["score"], flag_pole)
    item.y_vel = record["y_vel"]
    for digit in item.digit_list:
        digit.rect.y = record["display_y"]
    return item


def _require(condition):
    if not condition:
        raise ValueError("Invalid snapshot")


def _integer(value, minimum=-(2 ** 28), maximum=2 ** 28):
    _require(type(value) is int and minimum <= value <= maximum)


def _number(value, minimum=-1e12):
    _require(type(value) in (int, float) and minimum <= value <= 1e12 and isfinite(value))


def _number_fields(record, fields, minimum=-1e12):
    for field in fields:
        _number(record[field], minimum)


def _boolean_fields(record, fields):
    for field in fields:
        _require(type(record[field]) is bool)


def _timer_fields(record, fields):
    for field in fields:
        if record[field] is not None:
            _number(record[field], 0)


def _check_sprite(record, frame_count):
    rect = record["rect"]
    _require(isinstance(rect, list) and len(rect) == 4)
    for value in rect[:2]:
        _integer(value)
    for value in rect[2:]:
        _integer(value, 1, 256)
    _integer(record["frame_index"], 0, frame_count - 1)


class SaveManager:
    """Persist and validate snapshots using simple, explicit sprite records."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)

    def _path(self, slot_id, extension):
        _integer(slot_id, 1, c.MAX_SAVE_SLOTS)
        return self.output_dir / f"slot_{slot_id}.{extension}"

    @staticmethod
    def serialize_level(level):
        now = level.current_time
        hud = level.overhead_info_display
        player = _mario_record(level.mario, now)
        state = level.state
        info_state = level.game_info[c.LEVEL_STATE]
        if level.mario.state != player["state"]:
            state = info_state = c.NOT_FROZEN
        castle = next((sprite for sprite in level.flag_pole_group
                       if hasattr(sprite, "target_height")), None)
        return {
            "schema_version": 1,
            "level_name": getattr(level, "level_name", c.LEVEL1),
            "flagpole_x": level.flagpole_x,
            "run_history": asdict(level.run_history),
            "saved_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "game_info": {key: level.game_info[key] for key in GAME_FIELDS},
            "viewport_x": level.viewport.x,
            "overhead_time": hud.time,
            "overhead_elapsed": _elapsed(now, hud.current_time),
            "overhead_state": hud.state,
            "hud_coin": {"frame_index": hud.flashing_coin.frame_index,
                         "first_half": hud.flashing_coin.first_half,
                         "elapsed": _elapsed(now, hud.flashing_coin.timer)},
            "mario": player,
            "bricks": [_sprite_record(brick, now, BRICK_FIELDS) for brick in level.brick_group],
            "coin_boxes": [
                {**_sprite_record(box, now, BOX_FIELDS, ("animation_timer",)), "x": box.rect.x}
                for box in level.coin_box_group
            ],
            "active_checkpoints": [item.name for item in level.check_point_group],
            "enemies": [_entity_record(sprite, now) for sprite in level.enemy_group],
            "shells": [_entity_record(sprite, now) for sprite in level.shell_group],
            "powerups": [_entity_record(sprite, now) for sprite in level.powerup_group],
            "dying_sprites": [_entity_record(sprite, now) for sprite in level.sprites_about_to_die_group],
            "coins": [_sprite_record(item, now, COIN_FIELDS, ("animation_timer",))
                      for item in level.coin_group],
            "brick_pieces": [_sprite_record(item, now, PIECE_FIELDS) for item in level.brick_pieces_group],
            "moving_scores": [_score_record(item) for item in level.moving_score_list],
            "flag_score": _score_record(level.flag_score) if level.flag_score else None,
            "flag_score_total": level.flag_score_total,
            "flag": {"y": level.flag.rect.y, "state": level.flag.state},
            "castle_flag": None if castle is None else {"y": castle.rect.y, "state": castle.state},
            "state": state, "level_state": info_state, "done": level.done, "next": level.next,
            "death_timer": _optional_elapsed(now, level.death_timer),
            "flag_timer": _optional_elapsed(now, level.flag_timer),
        }

    @staticmethod
    def validate(snapshot):
        _require(isinstance(snapshot, dict))
        _integer(snapshot["schema_version"], 1, 1)
        _require(snapshot.get("level_name", c.LEVEL1) in VALID_LEVELS)
        if "flagpole_x" in snapshot:
            _integer(snapshot["flagpole_x"], 1, 9000)
        RunHistory.from_save(snapshot.get("run_history"))
        datetime.fromisoformat(snapshot["saved_at"])
        for key in GAME_FIELDS:
            _integer(snapshot["game_info"][key], 0)
        _integer(snapshot["viewport_x"], 0, 9000)
        _integer(snapshot["overhead_time"], 0, 401)
        _number(snapshot["overhead_elapsed"], 0)
        _require(snapshot["overhead_state"] in HUD_STATES)
        hud_coin = snapshot["hud_coin"]
        _integer(hud_coin["frame_index"], 0, 2)
        _boolean_fields(hud_coin, ("first_half",))
        _number(hud_coin["elapsed"], 0)
        for key in ("state", "level_state"):
            _require(snapshot[key] in LEVEL_STATES)
        _boolean_fields(snapshot, ("done",))
        _require(snapshot["next"] in NEXT_STATES and (not snapshot["done"] or snapshot["next"]))
        _timer_fields(snapshot, ("flag_timer", "death_timer"))
        _integer(snapshot["flag_score_total"], 0, 5000)
        flag = snapshot["flag"]
        _integer(flag["y"])
        _require(flag["state"] in (c.TOP_OF_POLE, c.SLIDE_DOWN, c.BOTTOM_OF_POLE))
        castle = snapshot["castle_flag"]
        if castle is not None:
            _integer(castle["y"])
            _require(castle["state"] in ("rising", c.RESTING))

        player = snapshot["mario"]
        for key in ("x", "bottom", "flag_pole_right", "fireball_count"):
            _integer(player[key])
        size = player["collision_size"]
        if size is not None:
            _require(isinstance(size, list) and len(size) == 2)
            for dimension in size:
                _integer(dimension, 1, 256)
        _integer(player["frame_index"], 0, 10)
        _integer(player["invincible_index"], 0, 3)
        _require(player["state"] in MARIO_STATES)
        _boolean_fields(player, MARIO_FLAGS)
        _number_fields(player, MARIO_FORCES)
        _timer_fields(player, (*MARIO_TIMERS, "invincible_elapsed", "hurt_elapsed"))
        _require(not player["invincible"] or player["invincible_elapsed"] is not None)

        checkpoints = snapshot["active_checkpoints"]
        _require(isinstance(checkpoints, list) and len(checkpoints) == len(set(checkpoints)))
        _require(set(checkpoints) <= CHECKPOINT_NAMES)
        SaveManager._validate_blocks(snapshot)
        SaveManager._validate_entities(snapshot)

        for group, frames, fields in (("coins", 4, COIN_FIELDS[1:]), ("brick_pieces", 2, PIECE_FIELDS)):
            _require(isinstance(snapshot[group], list))
            for record in snapshot[group]:
                _check_sprite(record, frames)
                _number_fields(record, fields)
                if group == "coins":
                    _require(record["state"] == c.SPIN)
                    _number(record["animation_timer"], 0)
        scores = snapshot["moving_scores"]
        _require(isinstance(scores, list))
        flag_score = snapshot["flag_score"]
        for record in scores + ([] if flag_score is None else [flag_score]):
            _integer(record["score"], 0, 5000)
            _number_fields(record, ("x", "y", "y_vel"))
            _integer(record["display_y"])

    @staticmethod
    def _validate_blocks(snapshot):
        max_blocks = 200 if snapshot.get("level_name", c.LEVEL1) == c.LEVEL2 else None
        for group, count, frames, contents in (
            ("bricks", max_blocks or 31, 2, (None, c.SIXCOINS, c.STAR)),
            ("coin_boxes", max_blocks or 13, 4, (c.COIN, c.MUSHROOM, c.FIREFLOWER, c.LIFE_MUSHROOM)),
        ):
            records = snapshot[group]
            _require(isinstance(records, list))
            ids = set()
            for record in records:
                _check_sprite(record, frames)
                slot_id = record["slot_id"]
                _integer(slot_id, 0, count - 1)
                _require(slot_id not in ids)
                ids.add(slot_id)
                _require(record["state"] in BLOCK_STATES and record["contents"] in contents)
                _integer(record["rest_height"])
                _number(record["y_vel"])
                if group == "bricks":
                    _integer(record["coin_total"], 0, 6)
                    _boolean_fields(record, ("powerup_in_box",))
                else:
                    _integer(record["x"])
                    _require(record["x"] == record["rect"][0])
                    _boolean_fields(record, ("first_half",))
                    _number(record["animation_timer"], 0)
            if group == "coin_boxes" and snapshot.get("level_name", c.LEVEL1) == c.LEVEL1:
                _require(set(range(12)) <= ids)

    @staticmethod
    def _validate_entities(snapshot):
        for group, allowed in (
            ("enemies", (c.GOOMBA, c.KOOPA)), ("shells", (c.KOOPA,)),
            ("powerups", POWERUP_STATES), ("dying_sprites", (c.GOOMBA, c.KOOPA, c.FIREBALL)),
        ):
            _require(isinstance(snapshot[group], list))
            for record in snapshot[group]:
                name = record["name"]
                _require(name in allowed)
                _require(record["direction"] in (c.LEFT, c.RIGHT))
                _number_fields(record, ("x_vel", "y_vel", "gravity"))
                if name in (c.GOOMBA, c.KOOPA):
                    states, frames = ENEMY_STATES, 4
                    _number_fields(record, ENEMY_TIMERS, 0)
                else:
                    states, frames = POWERUP_STATES[name]
                    if name == c.FIREBALL:
                        _number(record["animation_timer"], 0)
                    else:
                        _number(record["animate_timer"], 0)
                        _integer(record["box_height"])
                        _number(record["max_y_vel"], 0)
                _require(record["state"] in states)
                _check_sprite(record, frames)

    @staticmethod
    def restore_level(level, snapshot):
        from .components import bricks, castle_flag, coin, coin_box

        SaveManager.validate(snapshot)
        now = level.current_time
        level.persist.update({key: snapshot["game_info"][key] for key in GAME_FIELDS})
        level.persist[c.RUN_HISTORY] = RunHistory.from_save(snapshot.get("run_history"))
        level.reset_level(now, level.persist)
        level.viewport.x = snapshot["viewport_x"]
        SaveManager._restore_mario(level, snapshot["mario"], now)

        saved_bricks = {item["slot_id"]: item for item in snapshot["bricks"]}
        for brick in level.brick_group:
            if brick.slot_id not in saved_bricks:
                brick.kill()
                continue
            _restore_sprite(brick, saved_bricks[brick.slot_id], now, BRICK_FIELDS)
            brick.group = {c.SIXCOINS: level.coin_group, c.STAR: level.powerup_group}.get(brick.contents)
        boxes = {box.slot_id: box for box in level.coin_box_group}
        for record in snapshot["coin_boxes"]:
            box = boxes.get(record["slot_id"])
            if box is None:
                box = coin_box.Coin_box(record["x"], record["rest_height"])
                level.coin_box_group.add(box)
            _restore_sprite(box, record, now, BOX_FIELDS, ("animation_timer",))
            box.group = level.coin_group if box.contents == c.COIN else level.powerup_group
        active = set(snapshot["active_checkpoints"])
        for checkpoint in level.check_point_group:
            if checkpoint.name not in active:
                checkpoint.kill()
        for name, group in (("enemies", level.enemy_group), ("shells", level.shell_group),
                            ("powerups", level.powerup_group),
                            ("dying_sprites", level.sprites_about_to_die_group)):
            group.add(*(SaveManager._restore_entity(record, now) for record in snapshot[name]))
        level.mario_and_enemy_group.add(level.enemy_group)

        for record in snapshot["coins"]:
            item = coin.Coin(0, 0, level.moving_score_list)
            level.coin_group.add(_restore_sprite(item, record, now, COIN_FIELDS, ("animation_timer",)))
        for record in snapshot["brick_pieces"]:
            item = bricks.BrickPiece(0, 0, record["x_vel"], record["y_vel"])
            level.brick_pieces_group.add(_restore_sprite(item, record, now, PIECE_FIELDS))
        level.moving_score_list.extend(_restore_score(record) for record in snapshot["moving_scores"])
        record = snapshot["flag_score"]
        if record is not None:
            level.flag_score = _restore_score(record, flag_pole=True)
        level.flag_score_total = snapshot["flag_score_total"]
        level.flag.rect.y = snapshot["flag"]["y"]
        level.flag.state = snapshot["flag"]["state"]
        if snapshot["castle_flag"] is not None:
            flag = castle_flag.Flag(getattr(level, "castle_flag_x", 8745), 322)
            flag.rect.y = snapshot["castle_flag"]["y"]
            flag.state = snapshot["castle_flag"]["state"]
            level.flag_pole_group.add(flag)
        _apply(level, snapshot, ("state", "done", "next"))
        level.death_timer = _timer_anchor(now, snapshot["death_timer"])
        level.flag_timer = _timer_anchor(now, snapshot["flag_timer"])
        level.game_info[c.LEVEL_STATE] = snapshot["level_state"]
        level.game_info[c.MARIO_DEAD] = level.mario.dead
        SaveManager._restore_hud(level, snapshot, now)
        level.sound_manager.update(level.game_info, level.mario)

    @staticmethod
    def _restore_mario(level, record, now):
        player = level.mario
        _apply(player, record, (*MARIO_FLAGS, *MARIO_FORCES, "state", "frame_index",
                                "flag_pole_right", "invincible_index", "fireball_count"))
        player.current_time = now
        for name in MARIO_TIMERS:
            setattr(player, name, _timer_anchor(now, record[name]))
        for name in ("last_fireball_time", "invincible_animation_timer"):
            elapsed = record[name]
            setattr(player, name, now - elapsed if elapsed is not None else 0)
        player.invincible_start_timer = now - (record["invincible_elapsed"] or 0)
        player.hurt_invisible_timer2 = _timer_anchor(now, record["hurt_elapsed"])
        if player.invincible:
            frames = player.invincible_big_frames_list if player.big else player.invincible_small_frames_list
            player.right_frames, player.left_frames = frames[player.invincible_index]
        else:
            player.check_if_invincible()
            player.check_if_fire()
        frames = player.right_frames if player.facing_right else player.left_frames
        frame_index = player.frame_index
        if player.crouching and player.big:
            frame_index = 7
        elif player.state == c.FLAGPOLE:
            frame_index = 9
        elif player.state == c.BOTTOM_OF_POLE:
            frame_index = 10
        player.image = frames[frame_index]
        player.rect = player.image.get_rect()
        if record["collision_size"] is not None:
            player.rect.size = record["collision_size"]
        player.rect.x = record["x"]
        player.rect.bottom = record["bottom"]
        player.mask = pg.mask.from_surface(player.image)
        if player.in_castle:
            player.kill()

    @staticmethod
    def _restore_hud(level, snapshot, now):
        hud = level.overhead_info_display
        hud.time = snapshot["overhead_time"]
        hud.current_time = now - snapshot["overhead_elapsed"]
        hud.state = snapshot["overhead_state"]
        hud.score = level.game_info[c.SCORE]
        hud.update_score_images(hud.score_images, hud.score)
        hud.update_coin_total(level.game_info)
        hud.refresh_countdown_images()
        flashing_coin = hud.flashing_coin
        record = snapshot["hud_coin"]
        _apply(flashing_coin, record, ("frame_index", "first_half"))
        flashing_coin.timer = now - record["elapsed"]
        flashing_coin.image = flashing_coin.frames[flashing_coin.frame_index]

    @staticmethod
    def _restore_entity(record, now):
        from .components import enemies, powerups

        name = record["name"]
        if name in (c.GOOMBA, c.KOOPA):
            factory = enemies.Goomba if name == c.GOOMBA else enemies.Koopa
            return _restore_sprite(factory(), record, now, ENTITY_FIELDS, ENEMY_TIMERS)
        if name == c.FIREBALL:
            sprite = powerups.FireBall(0, 0, record["direction"] == c.RIGHT)
            return _restore_sprite(sprite, record, now, ENTITY_FIELDS, ("animation_timer",))
        factory = {c.MUSHROOM: powerups.Mushroom, c.LIFE_MUSHROOM: powerups.LifeMushroom,
                   c.FIREFLOWER: powerups.FireFlower, c.STAR: powerups.Star}[name]
        return _restore_sprite(factory(0, record["box_height"]), record, now,
                               POWERUP_FIELDS, ("animate_timer",))

    def save_slot(self, slot_id, level, surface=None):
        staged = []
        try:
            path = self._path(slot_id, "json")
            thumbnail = self._path(slot_id, "png")
            snapshot = level.export_state()
            self.validate(snapshot)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            preview = None
            if surface is not None:
                with BytesIO() as image:
                    pg.image.save(pg.transform.smoothscale(surface, (160, 120)), image, "slot.png")
                    preview = image.getvalue()
            snapshot["thumbnail_sha256"] = sha256(preview).hexdigest() if preview else None
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.output_dir,
                                    suffix=".json", delete=False) as output:
                staged_json = Path(output.name)
                staged.append(staged_json)
                json.dump(snapshot, output, ensure_ascii=False, allow_nan=False, indent=2)
            if preview is not None:
                with NamedTemporaryFile(dir=self.output_dir, suffix=".png", delete=False) as output:
                    staged_png = Path(output.name)
                    staged.append(staged_png)
                    output.write(preview)
                os.replace(staged_png, thumbnail)
            os.replace(staged_json, path)
            return True, f"已保存至槽位 {slot_id}", str(path)
        except (OSError, pg.error, ValueError, TypeError, KeyError) as exc:
            return False, f"存档失败  {exc}", None
        finally:
            for path in staged:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def load_slot(self, slot_id):
        try:
            path = self._path(slot_id, "json")
        except ValueError:
            return False, "无效的存档槽位", None
        try:
            with path.open(encoding="utf-8") as source:
                snapshot = json.load(source)
            self.validate(snapshot)
            return True, f"已读取槽位 {slot_id}", snapshot
        except FileNotFoundError:
            return False, "该槽位暂无存档", None
        except OSError as exc:
            return False, f"存档读取失败  {exc}", None
        except (ValueError, TypeError, KeyError, RecursionError):
            return False, "存档文件损坏或格式无效", None

    def list_slots(self):
        return [self.slot_summary(slot) for slot in range(1, c.MAX_SAVE_SLOTS + 1)]

    def slot_summary(self, slot_id, *, with_preview=True):
        success, message, snapshot = self.load_slot(slot_id)
        entry = {"slot_id": slot_id, "thumbnail": None, "message": message,
                 "status": "invalid", "level_name": None}
        if not success:
            if message == "该槽位暂无存档":
                entry["status"] = "empty"
            return entry

        level_name = snapshot.get("level_name", c.LEVEL1)
        flagpole_x = snapshot.get("flagpole_x") or _default_flagpole_x(level_name)
        progress = min(100, max(0, snapshot["mario"]["x"] / flagpole_x * 100))
        if snapshot["flag"]["state"] != c.TOP_OF_POLE:
            progress = 100
        entry.update(status="saved", level_name=level_name, saved_at=snapshot["saved_at"],
                     score=snapshot["game_info"][c.SCORE], coins=snapshot["game_info"][c.COIN_TOTAL],
                     time=snapshot["overhead_time"], progress=progress)
        if with_preview:
            try:
                digest = snapshot.get("thumbnail_sha256")
                if digest:
                    preview = self._path(slot_id, "png").read_bytes()
                    if sha256(preview).hexdigest() == digest:
                        entry["thumbnail"] = pg.image.load(BytesIO(preview), "slot.png")
            except (OSError, pg.error):
                pass
        return entry
