"""Keyboard-driven game overlays, drawn after the clean game frame."""

from pathlib import Path
import os

import pygame as pg
from .. import constants as c


WHITE = (241, 246, 255)
MUTED = (179, 195, 221)
BLUE = (116, 188, 255)
MARIO_RED = (229, 37, 33)
MARIO_DARK_RED = (146, 20, 18)
MARIO_GOLD = (251, 208, 0)
MARIO_GOLD_DARK = (184, 122, 12)
LUIGI_GREEN = (67, 176, 71)
NES_NAVY = (20, 24, 44)


ROYAL_BLUE = (44, 88, 176)
ROYAL_BLUE_HI = (112, 166, 255)
ROYAL_BLUE_LO = (24, 52, 114)


def draw_panel(surface, rect, *, header_h=0, header_color=None, header_hi=None, header_lo=None, body_alpha=242):
    """Draw a unified Nintendo NES double-bordered black-gold panel with optional colored header and rivets."""
    panel = pg.Surface(rect.size, pg.SRCALPHA)
    w, h = rect.size
    pg.draw.rect(panel, (10, 10, 16, 246), pg.Rect(0, 0, w, h))
    pg.draw.rect(panel, MARIO_GOLD, pg.Rect(2, 2, w - 4, h - 4))
    pg.draw.rect(panel, MARIO_GOLD_DARK, pg.Rect(4, 4, w - 8, h - 8))
    pg.draw.rect(panel, (*NES_NAVY, body_alpha), pg.Rect(6, 6, w - 12, h - 12))
    if header_h > 0 and header_color is not None:
        header = pg.Rect(6, 6, w - 12, header_h)
        pg.draw.rect(panel, header_color, header)
        if header_hi is not None:
            pg.draw.line(panel, header_hi, (header.left, header.top), (header.right - 1, header.top), 2)
        if header_lo is not None:
            pg.draw.line(panel, header_lo, (header.left, header.bottom - 1), (header.right - 1, header.bottom - 1), 2)
    for bx, by in ((10, 10), (w - 14, 10), (10, h - 14), (w - 14, h - 14)):
        pg.draw.rect(panel, MARIO_GOLD, pg.Rect(bx, by, 4, 4))
        pg.draw.rect(panel, (18, 18, 24), pg.Rect(bx + 1, by + 1, 2, 2))
    surface.blit(panel, rect.topleft)


def draw_keycap(surface, overlay, x, y, key_txt, desc=None, height=18):
    """Draw a golden question-block style keycap chip with optional description text; returns total width."""
    key_font = overlay.small_font if not key_txt.isascii() else overlay.retro_small
    kw = key_font.size(key_txt)[0] + 10
    cap = pg.Rect(x, y, kw, height)
    pg.draw.rect(surface, (12, 12, 18), cap.inflate(2, 2))
    pg.draw.rect(surface, MARIO_GOLD, cap)
    pg.draw.line(surface, (255, 245, 175), (cap.left, cap.top), (cap.right - 1, cap.top), 1)
    pg.draw.line(surface, MARIO_GOLD_DARK, (cap.left, cap.bottom - 1), (cap.right - 1, cap.bottom - 1), 1)
    overlay.label(surface, key_txt, (cap.x + 5, cap.y + max(1, (height - key_font.get_height()) // 2)),
                  (42, 20, 6), key_font)
    total = kw
    if desc:
        dw = overlay.label(surface, desc, (cap.right + 4, y), (245, 248, 255), overlay.small_font, shadow=True)
        total += 4 + dw
    return total


def draw_nes_button(surface, rect, label, overlay, selected=False):
    """Draw a beveled NES-style button with crisp top highlight and dark outline."""
    pg.draw.rect(surface, (10, 12, 20), rect.inflate(2, 2))
    bg = MARIO_GOLD if selected else (40, 56, 86)
    hi = (255, 246, 178) if selected else (76, 102, 146)
    lo = MARIO_GOLD_DARK if selected else (22, 32, 54)
    fg = (32, 18, 6) if selected else WHITE
    pg.draw.rect(surface, bg, rect)
    pg.draw.line(surface, hi, (rect.left, rect.top), (rect.right - 1, rect.top), 2)
    pg.draw.line(surface, lo, (rect.left, rect.bottom - 1), (rect.right - 1, rect.bottom - 1), 2)
    tw, th = overlay.font.size(label)
    overlay.label(surface, label, (rect.centerx - tw // 2, rect.centery - th // 2 - 1), fg, shadow=not selected)


def _shade(surface, alpha):
    shade = pg.Surface(surface.get_size(), pg.SRCALPHA)
    shade.fill((9, 16, 32, alpha))
    surface.blit(shade, (0, 0))


def _retro_font(size):
    fixedsys = Path(__file__).resolve().parents[2] / "resources" / "fonts" / "Fixedsys500c.ttf"
    if fixedsys.exists():
        try:
            return pg.font.Font(str(fixedsys), size)
        except (OSError, pg.error):
            pass
    return pg.font.SysFont("consolas,couriernew,monospace", size, bold=True)


def _font(size):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("msyh.ttc", "simhei.ttf", "Deng.ttf"):
        try:
            return pg.font.Font(str(fonts / name), size)
        except (OSError, pg.error):
            continue
    return pg.font.SysFont("notosanscjksc,wenquanyizenhei,pingfangsc,simhei", size)


class UIOverlay:
    def __init__(self):
        self.font = _font(16)
        self.small_font = _font(13)
        self.retro_font = _retro_font(15)
        self.retro_small = _retro_font(13)
        self.title_font = _font(24)
        self.show_hints = True
        self.show_ai_details = False
        self.toast = None

    def label(self, surface, text, position, color=WHITE, font=None, shadow=False):
        active_font = font or self.font
        if shadow:
            sh = active_font.render(text, True, (12, 12, 18))
            surface.blit(sh, (position[0] + 1, position[1] + 1))
        image = active_font.render(text, True, color)
        surface.blit(image, position)
        return image.get_width()

    def notify(self, success, message):
        self.toast = (success, str(message).partition("\n")[0], pg.time.get_ticks())

    def draw_hints(self, surface, menu=False):
        if not self.show_hints and not menu:
            return
        bar_h = 26
        if menu:
            items = (("↑/↓", "选择"), ("Enter", "确认"), ("2", "地下关"), ("F12", "截图"))
            y = surface.get_height() - bar_h
        else:
            items = (
                ("空格/A", "跳"),
                ("S", "跑"),
                ("Tab", "AI托管"),
                ("V", "AI详情"),
                ("C", "作弊"),
                ("F6/F9", "存取"),
                ("F12", "截图"),
                ("ESC", "暂停"),
                ("H", "隐藏"),
            )
            y = 0

        bar = pg.Surface((surface.get_width(), bar_h), pg.SRCALPHA)
        bar.fill((*NES_NAVY, 228))
        line_y = 0 if menu else bar_h - 2
        pg.draw.rect(bar, MARIO_GOLD, pg.Rect(0, line_y, bar.get_width(), 2))

        # Measure total width so keycap chips are perfectly centered
        chips = []
        total_w = 0
        gap = 12
        for key_txt, desc in items:
            key_font = self.small_font if not key_txt.isascii() else self.retro_small
            kw = key_font.size(key_txt)[0] + 10
            dw = self.small_font.size(desc)[0]
            chips.append((key_txt, desc, kw, dw))
            total_w += kw + 4 + dw + gap
        total_w -= gap

        x = max(8, (bar.get_width() - total_w) // 2)
        for key_txt, desc, kw, dw in chips:
            draw_keycap(bar, self, x, 4 if not menu else 5, key_txt, desc, height=17)
            x += kw + 4 + dw + gap
        surface.blit(bar, (0, y))

    def draw_toast(self, surface, *, above_menu_hints=False):
        if self.toast is None:
            return
        success, message, start = self.toast
        elapsed = pg.time.get_ticks() - start
        if elapsed >= 2500:
            self.toast = None
            return
        while self.font.size(message)[0] > surface.get_width() - 88:
            message = message[:-2].rstrip("…") + "…"
        width = self.font.size(message)[0] + 54
        height = 36
        card = pg.Surface((width, height), pg.SRCALPHA)
        accent = LUIGI_GREEN if success else MARIO_RED
        pg.draw.rect(card, (10, 10, 16, 246), card.get_rect())
        pg.draw.rect(card, accent, pg.Rect(2, 2, width - 4, height - 4))
        pg.draw.rect(card, (*NES_NAVY, 244), pg.Rect(4, 4, width - 8, height - 8))
        badge = pg.Rect(8, 8, 20, 20)
        pg.draw.rect(card, accent, badge)
        pg.draw.rect(card, MARIO_GOLD, badge, 1)
        icon = "★" if success else "!"
        icon_font = self.small_font if not icon.isascii() else self.retro_small
        iw = icon_font.size(icon)[0]
        self.label(card, icon, (badge.centerx - iw // 2, badge.y + 1), (255, 250, 220), icon_font)
        self.label(card, message, (36, 7), WHITE, shadow=True)
        card.set_alpha(min(255, int((2500 - elapsed) * 255 / 450)))
        bottom_gap = 34 if above_menu_hints else 10
        surface.blit(card, ((surface.get_width() - width) // 2, surface.get_height() - height - bottom_gap))

    def draw_ai_hud(self, surface, ai_controller):
        """Render Nintendo-styled top-right PPO semantic radar, action probabilities, and V(s)."""
        if not ai_controller.enabled or ai_controller.last_grid is None:
            return
        expanded = self.show_ai_details
        panel_w, panel_h = (232, 290) if expanded else (188, 158)
        panel = pg.Surface((panel_w, panel_h), pg.SRCALPHA)

        # Classic NES double-bordered box: black outline, Mario Gold rim, deep navy body
        pg.draw.rect(panel, (10, 10, 16, 244), panel.get_rect())
        pg.draw.rect(panel, MARIO_GOLD, pg.Rect(2, 2, panel_w - 4, panel_h - 4))
        pg.draw.rect(panel, MARIO_GOLD_DARK, pg.Rect(4, 4, panel_w - 8, panel_h - 8))
        pg.draw.rect(panel, (*NES_NAVY, 236), pg.Rect(6, 6, panel_w - 12, panel_h - 12))

        # Luigi Pipe-Green header bar + 4 corner rivets
        header = pg.Rect(6, 6, panel_w - 12, 32)
        pg.draw.rect(panel, LUIGI_GREEN, header)
        pg.draw.line(panel, (148, 238, 152), (header.left, header.top), (header.right - 1, header.top), 2)
        pg.draw.line(panel, (34, 108, 38), (header.left, header.bottom - 1), (header.right - 1, header.bottom - 1), 2)
        for bx, by in ((10, 10), (panel_w - 14, 10), (10, panel_h - 14), (panel_w - 14, panel_h - 14)):
            pg.draw.rect(panel, MARIO_GOLD, pg.Rect(bx, by, 4, 4))
            pg.draw.rect(panel, (18, 18, 24), pg.Rect(bx + 1, by + 1, 2, 2))

        lvl_tag = "1-2" if getattr(ai_controller, "active_level", "level1") == "level2" else "1-1"
        title = f"PPO AI ({lvl_tag})" if expanded else f"AI ({lvl_tag})"
        self.label(panel, title, (20, 13), (255, 252, 224), self.retro_font, shadow=True)

        # Golden V(s) value pill in header
        if expanded:
            v_txt = f"V:{ai_controller.last_value:5.1f}"
            vw = self.retro_small.size(v_txt)[0] + 10
            v_pill = pg.Rect(panel_w - vw - 14, 11, vw, 20)
            pg.draw.rect(panel, (18, 32, 24), v_pill)
            pg.draw.rect(panel, MARIO_GOLD, v_pill, 1)
            self.label(panel, v_txt, (v_pill.x + 5, v_pill.y + 3), MARIO_GOLD, self.retro_small)
        else:
            label = "V 详情"
            self.label(panel, label, (panel_w - self.small_font.size(label)[0] - 16, 14),
                       WHITE, self.small_font, shadow=True)

        # Mini 13x16 semantic radar screen with CRT border
        grid = ai_controller.last_grid
        cell = 9 if expanded else 6
        radar_w, radar_h = 16 * cell, 13 * cell
        rx0 = (panel_w - radar_w) // 2
        ry0 = 46
        screen_rect = pg.Rect(rx0 - 3, ry0 - 3, radar_w + 6, radar_h + 6)
        pg.draw.rect(panel, (8, 12, 22), screen_rect)
        pg.draw.rect(panel, (76, 98, 136), screen_rect, 1)

        for r in range(grid.shape[1]):
            for col in range(grid.shape[2]):
                color = None
                if grid[1, r, col] > 0.5:
                    color = MARIO_RED  # Enemy
                elif grid.shape[0] > 3 and grid[3, r, col] > 0.5:
                    color = (94, 240, 150)  # Powerup / Flag
                elif grid[2, r, col] > 0.5:
                    color = MARIO_GOLD  # Unopened box
                elif grid[0, r, col] > 0.5:
                    color = (92, 136, 196)  # Terrain
                if color is not None:
                    pg.draw.rect(panel, color, pg.Rect(rx0 + col * cell, ry0 + r * cell, cell - 1, cell - 1))
        # Mario reference column marker (LOOKBACK_COLS = 3)
        pg.draw.rect(panel, (255, 255, 255), pg.Rect(rx0 + 3 * cell, ry0 + 10 * cell, cell - 1, cell - 1), 1)

        # Compact color legend row (horizontally centered away from corner rivets)
        ly = ry0 + radar_h + 7
        legend_items = (((92, 136, 196), "地形"), (MARIO_RED, "敌"), (MARIO_GOLD, "箱"), ((94, 240, 150), "道具"))
        lgap = 8 if expanded else 6
        legend_w = sum(11 + self.small_font.size(t)[0] for _, t in legend_items) + lgap * (len(legend_items) - 1)
        lx = max(14, (panel_w - legend_w) // 2)
        for lcol, ltxt in legend_items:
            pg.draw.rect(panel, lcol, pg.Rect(lx, ly + 4, 8, 8))
            lx += 11 + self.label(panel, ltxt, (lx + 11, ly), MUTED, self.small_font) + lgap

        # Action probability bars
        probs = ai_controller.last_probs
        names = ai_controller.action_names
        if expanded and probs is not None and len(names) == len(probs):
            by = ly + 21
            for idx, (name, prob) in enumerate(zip(names, probs)):
                active = idx == ai_controller.last_action
                txt_color = MARIO_GOLD if active else MUTED
                self.label(panel, f"{name[:9]:9s}", (14, by), txt_color, self.retro_small, shadow=active)
                bar_x, bar_w = 96, 86
                track = pg.Rect(bar_x, by + 2, bar_w, 10)
                pg.draw.rect(panel, (14, 18, 34), track)
                pg.draw.rect(panel, (58, 72, 102), track, 1)
                fill_w = max(2, int((bar_w - 2) * float(prob)))
                fill_color = LUIGI_GREEN if active else BLUE
                pg.draw.rect(panel, fill_color, pg.Rect(bar_x + 1, by + 3, fill_w, 8))
                if active:
                    pg.draw.rect(panel, MARIO_GOLD, track, 1)
                self.label(panel, f"{int(round(float(prob) * 100)):2d}%", (188, by), txt_color, self.retro_small)
                by += 16

        surface.blit(panel, (surface.get_width() - panel_w - 10, 84))

    def draw_cheat_panel(self, surface, cheats, show_panel=False):
        """Render Nintendo / Super Mario themed cheat status badge and C-key panel."""
        active_tags = []
        if cheats["god_mode"]:
            active_tags.append("无敌")
        if cheats["air_jump"]:
            active_tags.append("连跳")
        if active_tags and not show_panel:
            badge_text = "★ CHEAT: " + " · ".join(active_tags)
            w = self.small_font.size(badge_text)[0] + 22
            badge = pg.Surface((w, 26), pg.SRCALPHA)
            pg.draw.rect(badge, (*MARIO_RED, 232), badge.get_rect())
            pg.draw.rect(badge, MARIO_GOLD, badge.get_rect(), 2)
            pg.draw.rect(badge, (16, 16, 24), badge.get_rect().inflate(-4, -4), 1)
            self.label(badge, badge_text, (10, 4), (255, 248, 210), self.small_font, shadow=True)
            surface.blit(badge, (10, 84))

        if not show_panel:
            return

        panel_w, panel_h = 264, 174
        panel = pg.Surface((panel_w, panel_h), pg.SRCALPHA)

        # Classic NES double-bordered box: outer black outline, Mario Gold rim, deep navy body
        pg.draw.rect(panel, (10, 10, 16, 245), panel.get_rect())
        pg.draw.rect(panel, MARIO_GOLD, pg.Rect(2, 2, panel_w - 4, panel_h - 4))
        pg.draw.rect(panel, MARIO_GOLD_DARK, pg.Rect(4, 4, panel_w - 8, panel_h - 8))
        pg.draw.rect(panel, (*NES_NAVY, 240), pg.Rect(6, 6, panel_w - 12, panel_h - 12))

        # Mario Red arcade header bar + pixel bolts like the title signboard
        header = pg.Rect(6, 6, panel_w - 12, 32)
        pg.draw.rect(panel, MARIO_RED, header)
        pg.draw.line(panel, (255, 118, 104), (header.left, header.top), (header.right - 1, header.top), 2)
        pg.draw.line(panel, MARIO_DARK_RED, (header.left, header.bottom - 1), (header.right - 1, header.bottom - 1), 2)
        for bx, by in ((10, 10), (panel_w - 14, 10), (10, panel_h - 14), (panel_w - 14, panel_h - 14)):
            pg.draw.rect(panel, MARIO_GOLD, pg.Rect(bx, by, 4, 4))
            pg.draw.rect(panel, (18, 18, 24), pg.Rect(bx + 1, by + 1, 2, 2))

        self.label(panel, "MARIO CHEAT BOX", (22, 13), (255, 245, 200), self.retro_font, shadow=True)
        self.label(panel, "[C]", (panel_w - 42, 14), MARIO_GOLD, self.retro_small, shadow=True)

        rows = (
            ("1", "无敌金身", "ON" if cheats["god_mode"] else "OFF", cheats["god_mode"]),
            ("2", "火力马里奥", "GET", False),
            ("3", "空中无限连跳", "ON" if cheats["air_jump"] else "OFF", cheats["air_jump"]),
            ("4", "跳关 1-1 / 1-2", "WARP", False),
        )
        y = 48
        for key_txt, title, state_text, is_on in rows:
            # Question-block style golden keycap
            cap = pg.Rect(16, y, 22, 22)
            pg.draw.rect(panel, (18, 12, 8), cap.inflate(2, 2))
            pg.draw.rect(panel, MARIO_GOLD, cap)
            pg.draw.line(panel, (255, 244, 170), (cap.left, cap.top), (cap.right - 1, cap.top), 2)
            pg.draw.line(panel, MARIO_GOLD_DARK, (cap.left, cap.bottom - 1), (cap.right - 1, cap.bottom - 1), 2)
            self.label(panel, key_txt, (cap.x + 7, cap.y + 3), (48, 24, 6), self.retro_small)

            # Chinese feature label
            self.label(panel, title, (48, y + 2), (250, 250, 255), self.small_font, shadow=True)

            # Nintendo Pipe-Green ON / Brick-Red WARP / Slate OFF pill
            pill = pg.Rect(panel_w - 66, y + 1, 50, 20)
            if is_on:
                bg_col, bd_col, txt_col = LUIGI_GREEN, (164, 244, 168), (255, 255, 255)
            elif state_text in ("GET", "WARP"):
                bg_col, bd_col, txt_col = (44, 88, 176), (132, 186, 255), (255, 248, 220)
            else:
                bg_col, bd_col, txt_col = (54, 58, 82), (104, 110, 140), (195, 202, 224)
            pg.draw.rect(panel, bg_col, pill)
            pg.draw.rect(panel, bd_col, pill, 1)
            tw = self.retro_small.size(state_text)[0]
            self.label(panel, state_text, (pill.centerx - tw // 2, pill.y + 3), txt_col, self.retro_small, shadow=True)
            y += 29

        surface.blit(panel, (10, 84))


class SaveLoadModal:
    ACTIONS = (("save", "存档"), ("load", "读档"), ("capture", "截图"),
               ("resume", "继续游戏"), ("menu", "返回主菜单"))

    def __init__(self, save_manager, slot_id, load_only=False):
        self.save_manager = save_manager
        self.load_only = load_only
        self.actions = self.ACTIONS[1:2] if load_only else self.ACTIONS
        self.slot_index = slot_id - 1
        self.action_index = 0 if load_only else next(i for i, (action, _) in enumerate(self.actions) if action == "resume")
        self.refresh()

    @property
    def slot_id(self):
        return self.slot_index + 1

    def refresh(self):
        self.slots = self.save_manager.list_slots()

    def handle_key(self, key):
        if key in (pg.K_ESCAPE, pg.K_p):
            return "resume"
        if key in (pg.K_UP, pg.K_DOWN):
            step = 1 if key == pg.K_DOWN else -1
            self.slot_index = (self.slot_index + step) % len(self.slots)
        elif key in (pg.K_LEFT, pg.K_RIGHT):
            step = 1 if key == pg.K_RIGHT else -1
            self.action_index = (self.action_index + step) % len(self.actions)
        elif key in (pg.K_RETURN, pg.K_KP_ENTER):
            return self.actions[self.action_index][0]
        return None

    def draw(self, surface, overlay):
        _shade(surface, 191)
        panel = pg.Rect((surface.get_width() - 664) // 2, 14, 664, 534)
        header_col = ROYAL_BLUE if self.load_only else MARIO_RED
        header_hi = ROYAL_BLUE_HI if self.load_only else (255, 118, 104)
        header_lo = ROYAL_BLUE_LO if self.load_only else MARIO_DARK_RED
        draw_panel(surface, panel, header_h=40, header_color=header_col, header_hi=header_hi, header_lo=header_lo)

        title = "读取游戏存档" if self.load_only else "游戏暂停"
        sub = "LOAD SAVED GAME" if self.load_only else "PAUSE MENU"
        overlay.label(surface, title, (panel.x + 22, panel.y + 11), (255, 250, 224), overlay.title_font, shadow=True)
        sw = overlay.retro_font.size(sub)[0]
        overlay.label(surface, sub, (panel.right - sw - 22, panel.y + 18), MARIO_GOLD, overlay.retro_font, shadow=True)

        for index, slot in enumerate(self.slots):
            row = pg.Rect(panel.x + 19, panel.y + 56 + index * 130, panel.w - 38, 124)
            self.draw_slot(surface, overlay, row, slot, index == self.slot_index)

        x = panel.x + 20
        y = panel.y + 454
        for index, (_, label) in enumerate(self.actions):
            width = overlay.font.size(label)[0] + 36
            button = pg.Rect(x, y, width, 32)
            draw_nes_button(surface, button, label, overlay, selected=(index == self.action_index))
            x += width + 12

        guides = (("↑/↓", "选槽位"), ("Enter", "确认"), ("ESC", "返回")) if self.load_only else (
            ("↑/↓", "选槽位"), ("←/→", "选操作"), ("Enter", "确认"), ("ESC/P", "继续")
        )
        gx = panel.x + 20
        gy = panel.bottom - 34
        for k_txt, desc in guides:
            gx += draw_keycap(surface, overlay, gx, gy, k_txt, desc, height=18) + 16

    @staticmethod
    def draw_slot(surface, overlay, row, slot, selected):
        pg.draw.rect(surface, (42, 44, 65) if selected else (26, 35, 57), row)
        pg.draw.rect(surface, MARIO_GOLD if selected else (53, 72, 105), row, 2 if selected else 1)
        preview = pg.Rect(row.x + 8, row.y + 3, 160, 120)
        if slot["thumbnail"] is not None:
            surface.blit(pg.transform.scale(slot["thumbnail"], preview.size), preview)
        else:
            pg.draw.rect(surface, NES_NAVY, preview)
            for x in range(preview.left + 4, preview.right - 5, 10):
                pg.draw.line(surface, MUTED, (x, preview.top), (x + 4, preview.top))
                pg.draw.line(surface, MUTED, (x, preview.bottom - 1), (x + 4, preview.bottom - 1))
            for y in range(preview.top + 4, preview.bottom - 5, 10):
                pg.draw.line(surface, MUTED, (preview.left, y), (preview.left, y + 4))
                pg.draw.line(surface, MUTED, (preview.right - 1, y), (preview.right - 1, y + 4))
            label = "空存档槽" if slot["status"] == "empty" else "无预览"
            overlay.label(surface, label, (preview.centerx - overlay.font.size(label)[0] // 2,
                                          preview.centery - 10), MUTED)
        x, y = row.x + 185, row.y + 9
        world = c.WORLD_LABELS.get(slot["level_name"])
        title = f"槽位 {slot['slot_id']} · {world}" if world else f"槽位 {slot['slot_id']}"
        overlay.label(surface, title, (x, y), MARIO_GOLD if selected else WHITE)
        if slot["status"] != "saved":
            overlay.label(surface, "暂无存档" if slot["status"] == "empty" else "存档无法读取",
                          (x, y + 37), MUTED)
            return
        stamp = slot["saved_at"][:19].replace("T", " ")
        overlay.label(surface, stamp, (row.right - overlay.small_font.size(stamp)[0] - 16, y + 3),
                      MUTED, overlay.small_font)
        overlay.label(surface, f"分数 {slot['score']}     金币 {slot['coins']}     剩余时间 {slot['time']}",
                      (x, y + 31))
        overlay.label(surface, f"关卡进度 {int(slot['progress'])}%", (x, y + 61), MUTED)
        track = pg.Rect(x, y + 89, row.right - x - 18, 9)
        pg.draw.rect(surface, (15, 26, 46), track)
        track.width = round(track.width * slot["progress"] / 100)
        pg.draw.rect(surface, MARIO_GOLD if selected else BLUE, track)


class OverwriteDialog:
    def __init__(self, slot, current_level):
        self.slot_id = slot["slot_id"]
        self.old_world = c.WORLD_LABELS.get(slot["level_name"], "无法识别的关卡")
        self.current_world = c.WORLD_LABELS[current_level]
        self.confirm_selected = False

    def handle_key(self, key):
        if key in (pg.K_ESCAPE, pg.K_p):
            return False
        if key in (pg.K_LEFT, pg.K_RIGHT):
            self.confirm_selected = not self.confirm_selected
        if key in (pg.K_RETURN, pg.K_KP_ENTER):
            return self.confirm_selected
        return None

    def draw(self, surface, overlay):
        _shade(surface, 156)
        panel = pg.Rect(0, 0, 464, 212)
        panel.center = surface.get_rect().center
        draw_panel(surface, panel, header_h=38, header_color=MARIO_RED,
                   header_hi=(255, 118, 104), header_lo=MARIO_DARK_RED)
        overlay.label(surface, f"覆盖槽位 {self.slot_id}？", (panel.x + 22, panel.y + 10),
                      (255, 250, 224), overlay.title_font, shadow=True)
        overlay.label(surface, "OVERWRITE", (panel.right - 98, panel.y + 17),
                      MARIO_GOLD, overlay.retro_small, shadow=True)
        overlay.label(surface, f"已有存档  {self.old_world}", (panel.x + 24, panel.y + 60), WHITE, shadow=True)
        overlay.label(surface, f"当前关卡  {self.current_world}", (panel.x + 24, panel.y + 88), MARIO_GOLD, shadow=True)
        for index, label in enumerate(("取消", "覆盖存档")):
            button = pg.Rect(panel.x + 24 + index * 126, panel.y + 126, 112, 32)
            draw_nes_button(surface, button, label, overlay, selected=(bool(index) == self.confirm_selected))
        gx = panel.x + 24
        for k_txt, desc in (("←/→", "选择"), ("Enter", "确认"), ("Esc", "取消")):
            gx += draw_keycap(surface, overlay, gx, panel.bottom - 34, k_txt, desc, height=18) + 14
