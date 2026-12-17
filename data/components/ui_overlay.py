"""Keyboard-driven game overlays in a unified classic NES black-and-white dialog box style."""

from pathlib import Path
import os

import pygame as pg
from .. import constants as c


WHITE = (242, 245, 252)
MUTED = (164, 172, 194)
BLUE = (116, 188, 255)
MARIO_RED = (229, 37, 33)
MARIO_GOLD = (248, 204, 72)
MARIO_GOLD_DARK = (176, 128, 24)
LUIGI_GREEN = (92, 214, 128)
NES_NAVY = (12, 14, 22)
NES_BORDER = (228, 232, 240)
NES_DIVIDER = (64, 70, 92)
KEYCAP_BG = (34, 38, 52)
KEYCAP_BORDER = (138, 146, 170)


def draw_panel(surface, rect, *, body_alpha=232, accent=False):
    """Draw a classic NES dialog box: black outer rim, crisp off-white pixel border, deep charcoal body."""
    panel = pg.Surface(rect.size, pg.SRCALPHA)
    w, h = rect.size
    border_col = MARIO_GOLD if accent else NES_BORDER
    pg.draw.rect(panel, (6, 7, 12, 246), pg.Rect(0, 0, w, h))
    pg.draw.rect(panel, border_col, pg.Rect(2, 2, w - 4, h - 4))
    pg.draw.rect(panel, (24, 28, 42, 246), pg.Rect(4, 4, w - 8, h - 8))
    pg.draw.rect(panel, (*NES_NAVY, body_alpha), pg.Rect(5, 5, w - 10, h - 10))
    surface.blit(panel, rect.topleft)


def draw_keycap(surface, overlay, x, y, key_txt, desc=None, height=18):
    """Draw a restrained dark-charcoal pixel keycap with optional label; returns total width."""
    key_font = overlay.small_font if not key_txt.isascii() else overlay.retro_small
    kw = key_font.size(key_txt)[0] + 10
    cap = pg.Rect(x, y, kw, height)
    pg.draw.rect(surface, (8, 9, 14), cap.inflate(2, 2))
    pg.draw.rect(surface, KEYCAP_BG, cap)
    pg.draw.rect(surface, KEYCAP_BORDER, cap, 1)
    overlay.label(
        surface,
        key_txt,
        (cap.x + 5, cap.y + max(1, (height - key_font.get_height()) // 2)),
        WHITE,
        key_font,
    )
    total = kw
    if desc:
        dw = overlay.label(surface, desc, (cap.right + 5, y), MUTED, overlay.small_font, shadow=True)
        total += 5 + dw
    return total


def draw_nes_button(surface, rect, label, overlay, selected=False):
    """Draw a classic NES dialog button with single Mario-gold focus highlight."""
    pg.draw.rect(surface, (6, 7, 12), rect.inflate(2, 2))
    if selected:
        pg.draw.rect(surface, MARIO_GOLD, rect)
        pg.draw.line(surface, (255, 244, 178), (rect.left, rect.top), (rect.right - 1, rect.top), 2)
        pg.draw.line(surface, MARIO_GOLD_DARK, (rect.left, rect.bottom - 1), (rect.right - 1, rect.bottom - 1), 2)
        fg = (22, 16, 8)
    else:
        pg.draw.rect(surface, (28, 32, 46), rect)
        pg.draw.rect(surface, (112, 120, 144), rect, 1)
        fg = WHITE
    tw, th = overlay.font.size(label)
    overlay.label(surface, label, (rect.centerx - tw // 2, rect.centery - th // 2 - 1), fg, shadow=not selected)


def _shade(surface, alpha):
    shade = pg.Surface(surface.get_size(), pg.SRCALPHA)
    shade.fill((6, 8, 16, alpha))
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
        self.large_font = _font(17)
        self.retro_font = _retro_font(15)
        self.retro_large = _retro_font(16)
        self.retro_small = _retro_font(12)
        self.title_font = _font(22)
        self.hero_font = _font(42)
        self.show_hints = False
        self.ai_detail_mode = 0  # 0: pill, 1: compact details, 2: large presentation details
        self.toast = None

    @property
    def show_ai_details(self) -> bool:
        return self.ai_detail_mode > 0

    @show_ai_details.setter
    def show_ai_details(self, value: bool) -> None:
        self.ai_detail_mode = 1 if value else 0

    def cycle_ai_details(self) -> int:
        self.ai_detail_mode = (self.ai_detail_mode + 1) % 3
        return self.ai_detail_mode

    def label(self, surface, text, position, color=WHITE, font=None, shadow=False):
        active_font = font or self.font
        if shadow:
            sh = active_font.render(text, True, (8, 9, 14))
            surface.blit(sh, (position[0] + 1, position[1] + 1))
        image = active_font.render(text, True, color)
        surface.blit(image, position)
        return image.get_width()

    def notify(self, success, message):
        self.toast = (success, str(message).partition("\n")[0], pg.time.get_ticks())

    def draw_hints(self, surface, menu=False, menu_selection=None):
        if menu:
            bar_h = 26
            bar = pg.Surface((surface.get_width(), bar_h), pg.SRCALPHA)
            bar.fill((*NES_NAVY, 185))
            if menu_selection == c.AI_DEMO:
                text = "Enter 开始 AI 演示 · 游戏中按 Tab 随时接手 · 2 地下关 · F12 截图"
            else:
                text = "↑/↓ 选择 · Enter 确认 · 2 地下关 · F12 截图"
            tw = self.small_font.size(text)[0]
            self.label(bar, text, ((bar.get_width() - tw) // 2, 4), WHITE, self.small_font, shadow=True)
            surface.blit(bar, (0, surface.get_height() - bar_h))
            return

        if not self.show_hints:
            # Item 04: slim dark translucent pill in bottom-right for reliable contrast over any tile
            cue = "Esc 暂停 · Tab AI · H 键位"
            cw, ch = self.small_font.size(cue)
            pw, ph = cw + 12, ch + 6
            pill = pg.Surface((pw, ph), pg.SRCALPHA)
            pg.draw.rect(pill, (*NES_NAVY, 200), pill.get_rect())
            pg.draw.rect(pill, NES_DIVIDER, pill.get_rect(), 1)
            self.label(pill, cue, (6, 3), WHITE, self.small_font, shadow=True)
            surface.blit(pill, (surface.get_width() - pw - 8, surface.get_height() - ph - 6))
            return

        # Items 01 & 02: isolated help overlay with dark shade and explicit pause/close footer
        _shade(surface, 152)
        panel = pg.Rect(0, 0, 468, 244)
        panel.center = (surface.get_width() // 2, surface.get_height() // 2 - 12)
        draw_panel(surface, panel, body_alpha=240)
        self.label(surface, "操作键位速查", (panel.x + 18, panel.y + 13), MARIO_GOLD, self.font, shadow=True)
        self.label(surface, "已暂停 · PAUSED", (panel.right - 118, panel.y + 15), MUTED, self.small_font)
        pg.draw.line(surface, NES_DIVIDER, (panel.x + 16, panel.y + 40), (panel.right - 16, panel.y + 40), 1)

        left_col = (
            ("← / →", "左右移动"),
            ("空格 / A", "跳跃"),
            ("S / Shift", "加速 / 火球"),
            ("ESC / P", "暂停与存取档"),
            ("F6 / F9", "快速存档 / 读档"),
        )
        right_col = (
            ("Tab", "开启 / 关闭 AI 托管"),
            ("V", "切换 AI 简洁/紧凑/大字"),
            ("C", "开发者作弊面板"),
            ("F12", "保存游戏截图"),
            ("H", "打开 / 关闭帮助"),
        )
        for col_idx, rows in enumerate((left_col, right_col)):
            cx = panel.x + 20 + col_idx * 224
            cy = panel.y + 52
            for key_txt, desc in rows:
                draw_keycap(surface, self, cx, cy, key_txt, desc, height=18)
                cy += 29

        pg.draw.line(surface, NES_DIVIDER, (panel.x + 16, panel.bottom - 36), (panel.right - 16, panel.bottom - 36), 1)
        footer = "H / Esc 关闭帮助并继续"
        fw = self.small_font.size(footer)[0]
        self.label(surface, footer, (panel.centerx - fw // 2, panel.bottom - 28), MARIO_GOLD, self.small_font, shadow=True)

    def draw_toast(self, surface, *, above_menu_hints=False):
        if self.toast is None:
            return
        success, message, start = self.toast
        elapsed = pg.time.get_ticks() - start
        if elapsed >= 2500:
            self.toast = None
            return
        while self.small_font.size(message)[0] > surface.get_width() - 80:
            message = message[:-2].rstrip("…") + "…"
        width = self.small_font.size(message)[0] + 40
        height = 30
        card = pg.Surface((width, height), pg.SRCALPHA)
        draw_panel(card, pg.Rect(0, 0, width, height), body_alpha=236)
        dot_col = LUIGI_GREEN if success else MARIO_RED
        pg.draw.rect(card, dot_col, pg.Rect(12, 12, 6, 6))
        self.label(card, message, (25, 6), WHITE, self.small_font, shadow=True)
        card.set_alpha(min(255, int((2500 - elapsed) * 255 / 450)))
        bottom_gap = 32 if above_menu_hints else 28
        surface.blit(card, ((surface.get_width() - width) // 2, surface.get_height() - height - bottom_gap))

    def draw_ai_hud(self, surface, ai_controller) -> int:
        """Render top-left 3-mode NES AI HUD (pill / compact / presentation large-font). Returns bottom y."""
        if not ai_controller.enabled or ai_controller.last_grid is None:
            return 0

        from ..ai_controller import ACTION_ZH, format_prob

        lvl_tag = "1-2" if getattr(ai_controller, "active_level", "level1") == "level2" else "1-1"
        source = getattr(ai_controller, "action_source", "model")
        if source == "guard" or getattr(ai_controller, "guarding", False):
            source_label, dot_col = "安全干预", MARIO_GOLD
        elif source == "recovery" or getattr(ai_controller, "_recovery_phase", None) is not None:
            source_label, dot_col = "脱困辅助", BLUE
        else:
            source_label, dot_col = "模型决策", LUIGI_GREEN

        x0, y0 = 12, 76
        if self.ai_detail_mode == 0:
            # Item 05: player-friendly concise status pill
            pill_title = f"AI 托管 · {lvl_tag}" if source_label == "模型决策" else f"{source_label} · {lvl_tag}"
            hint = "V 详情"
            pw = max(178, 28 + self.small_font.size(pill_title)[0] + 14 + self.small_font.size(hint)[0] + 12)
            pill = pg.Rect(x0, y0, pw, 28)
            draw_panel(surface, pill, body_alpha=228)
            pg.draw.rect(surface, dot_col, pg.Rect(pill.x + 11, pill.y + 11, 6, 6))
            self.label(surface, pill_title, (pill.x + 23, pill.y + 5), WHITE, self.small_font, shadow=True)
            hw = self.small_font.size(hint)[0]
            self.label(surface, hint, (pill.right - hw - 10, pill.y + 5), MUTED, self.small_font)
            return pill.bottom

        probs = ai_controller.last_probs
        names = ai_controller.action_names
        exec_act = int(getattr(ai_controller, "last_action", 0))
        model_act = int(getattr(ai_controller, "model_action", exec_act))
        if probs is not None and len(probs) > 0 and source_label == "模型决策":
            model_act = int(probs.argmax())
        overridden = source_label != "模型决策"
        recent_note = getattr(ai_controller, "last_intervention_note", "") if getattr(ai_controller, "last_intervention_timer", 0) > 0 else ""

        def _short_name(idx: int) -> str:
            if names and 0 <= idx < len(names):
                return (
                    names[idx]
                    .replace("RIGHT+RUN", "RUN")
                    .replace("SHORT_HOP", "HOP")
                    .replace("HIGH_JUMP", "JUMP")
                    .replace("LEFT+HOP", "L+HOP")
                )
            return str(idx)

        exec_prob_txt = format_prob(probs[exec_act]) if (probs is not None and 0 <= exec_act < len(probs)) else ""
        exec_zh = ACTION_ZH.get(exec_act, "")
        exec_summary = f"执行: {exec_zh} {_short_name(exec_act)}"
        if overridden and exec_prob_txt:
            exec_summary += f" (模型{exec_prob_txt})"

        if self.ai_detail_mode == 2:
            # Item 08: Large-font presentation mode (16-17px) in top-left, prioritizing action/probs/intervention
            has_note = bool(recent_note) and not overridden
            panel_h = 228 if has_note else 206
            panel = pg.Rect(x0, y0, 326, panel_h)
            draw_panel(surface, panel, body_alpha=238)
            pg.draw.rect(surface, dot_col, pg.Rect(panel.x + 14, panel.y + 15, 8, 8))
            self.label(surface, f"AI 演示 · {source_label}", (panel.x + 28, panel.y + 10),
                       MARIO_GOLD if overridden else WHITE, self.large_font, shadow=True)
            v_hint = "V 收起"
            vw = self.small_font.size(v_hint)[0]
            self.label(surface, v_hint, (panel.right - vw - 14, panel.y + 12), MUTED, self.small_font)
            pg.draw.line(surface, NES_DIVIDER, (panel.x + 12, panel.y + 37), (panel.right - 12, panel.y + 37), 1)

            self.label(surface, exec_summary, (panel.x + 14, panel.y + 42),
                       MARIO_GOLD if overridden else LUIGI_GREEN, self.font, shadow=True)

            if probs is not None and len(names) == len(probs):
                by = panel.y + 68
                name_x = panel.x + 14
                bar_x = panel.x + 114
                pct_w = self.retro_large.size("100%")[0]
                bar_w = panel.right - bar_x - pct_w - 20
                for idx, prob in enumerate(probs):
                    is_exec = idx == exec_act
                    is_model = idx == model_act
                    marker = "▶" if is_exec else " "
                    lbl_col = MARIO_GOLD if is_exec else (WHITE if is_model else MUTED)
                    self.label(surface, f"{marker}{_short_name(idx):5s}", (name_x, by), lbl_col, self.retro_large, shadow=is_exec)
                    track = pg.Rect(bar_x, by + 4, bar_w, 10)
                    pg.draw.rect(surface, (24, 28, 42), track)
                    fill_w = max(2, int(bar_w * float(prob))) if float(prob) > 0 else 0
                    bar_col = MARIO_GOLD if is_model else (LUIGI_GREEN if is_exec else (106, 118, 148))
                    if fill_w > 0:
                        pg.draw.rect(surface, bar_col, pg.Rect(bar_x, by + 4, fill_w, 10))
                    pct = format_prob(prob)
                    pw_cur = self.retro_large.size(pct)[0]
                    self.label(surface, pct, (panel.right - pw_cur - 14, by), lbl_col, self.retro_large)
                    by += 22

            if has_note:
                self.label(surface, f"上次: {recent_note}", (panel.x + 14, panel.bottom - 26), MUTED, self.small_font)
            return panel.bottom

        # Mode 1: Compact horizontal card (left: radar, right: model probs + explicit exec & source)
        has_note = bool(recent_note) and not overridden
        panel_h = 158 if has_note else 142
        panel = pg.Rect(x0, y0, 294, panel_h)
        draw_panel(surface, panel, body_alpha=234)

        grid = ai_controller.last_grid
        cell = 6
        rx0, ry0 = panel.x + 12, panel.y + 12
        radar_w, radar_h = 16 * cell, 13 * cell
        pg.draw.rect(surface, (6, 8, 14), pg.Rect(rx0 - 2, ry0 - 2, radar_w + 4, radar_h + 4))
        pg.draw.rect(surface, NES_DIVIDER, pg.Rect(rx0 - 2, ry0 - 2, radar_w + 4, radar_h + 4), 1)
        for r in range(grid.shape[1]):
            for col in range(grid.shape[2]):
                color = None
                if grid[1, r, col] > 0.5:
                    color = MARIO_RED
                elif grid.shape[0] > 3 and grid[3, r, col] > 0.5:
                    color = LUIGI_GREEN
                elif grid[2, r, col] > 0.5:
                    color = MARIO_GOLD
                elif grid[0, r, col] > 0.5:
                    color = (118, 142, 184)
                if color is not None:
                    pg.draw.rect(surface, color, pg.Rect(rx0 + col * cell, ry0 + r * cell, cell - 1, cell - 1))
        pg.draw.rect(surface, WHITE, pg.Rect(rx0 + 3 * cell, ry0 + 10 * cell, cell - 1, cell - 1), 1)

        ly = ry0 + radar_h + 6
        lx = rx0 - 1
        for lcol, ltxt in (((118, 142, 184), "地"), (MARIO_RED, "敌"), (MARIO_GOLD, "箱"), (LUIGI_GREEN, "道")):
            pg.draw.rect(surface, lcol, pg.Rect(lx, ly + 4, 5, 5))
            lx += 7 + self.label(surface, ltxt, (lx + 7, ly - 1), MUTED, self.small_font) + 5
        self.label(surface, "V 大字", (rx0, ly + 17), MUTED, self.small_font)

        # Right side: source badge + V(s) + model probs + explicit executed action
        col_x = rx0 + radar_w + 12
        col_right = panel.right - 12
        pg.draw.rect(surface, dot_col, pg.Rect(col_x, panel.y + 14, 6, 6))
        self.label(surface, source_label, (col_x + 10, panel.y + 9),
                   MARIO_GOLD if overridden else WHITE, self.small_font, shadow=True)
        v_txt = f"V:{ai_controller.last_value:4.0f}"
        vw = self.retro_small.size(v_txt)[0]
        self.label(surface, v_txt, (col_right - vw, panel.y + 11), MUTED, self.retro_small)
        pg.draw.line(surface, NES_DIVIDER, (col_x, panel.y + 28), (col_right, panel.y + 28), 1)

        self.label(surface, "模型建议", (col_x, panel.y + 30), MUTED, self.small_font)
        if probs is not None and len(names) == len(probs):
            by = panel.y + 46
            bar_x = col_x + 58
            pct_w = self.retro_small.size("100%")[0]
            bar_w = max(36, col_right - bar_x - pct_w - 6)
            for idx, prob in enumerate(probs):
                is_exec = idx == exec_act
                is_model = idx == model_act
                marker = "▶" if is_exec else " "
                txt_col = MARIO_GOLD if is_exec else (WHITE if is_model else MUTED)
                self.label(surface, f"{marker}{_short_name(idx):5s}", (col_x, by), txt_col, self.retro_small)
                track = pg.Rect(bar_x, by + 3, bar_w, 6)
                pg.draw.rect(surface, (24, 28, 42), track)
                fill_w = max(2, int(bar_w * float(prob))) if float(prob) > 0 else 0
                bar_col = MARIO_GOLD if is_model else (LUIGI_GREEN if is_exec else (106, 118, 148))
                if fill_w > 0:
                    pg.draw.rect(surface, bar_col, pg.Rect(bar_x, by + 3, fill_w, 6))
                pct = format_prob(prob)
                pw_cur = self.retro_small.size(pct)[0]
                self.label(surface, pct, (col_right - pw_cur, by), txt_col, self.retro_small)
                by += 12

        exec_y = panel.y + 120
        self.label(surface, exec_summary, (col_x, exec_y), MARIO_GOLD if overridden else LUIGI_GREEN, self.small_font)
        if has_note:
            self.label(surface, f"上次: {recent_note}", (panel.x + 12, panel.bottom - 22), MUTED, self.small_font)
        return panel.bottom

    def draw_cheat_panel(self, surface, cheats, show_panel=False, top_y=76):
        """Render restrained NES black-and-white cheat badge and C-key panel."""
        active_tags = []
        if cheats["god_mode"]:
            active_tags.append("无敌")
        if cheats["air_jump"]:
            active_tags.append("连跳")
        if active_tags and not show_panel:
            badge_text = "作弊: " + " · ".join(active_tags)
            w = self.small_font.size(badge_text)[0] + 34
            badge = pg.Rect(12, top_y, w, 26)
            draw_panel(surface, badge, body_alpha=226)
            pg.draw.rect(surface, MARIO_RED, pg.Rect(badge.x + 11, badge.y + 10, 6, 6))
            self.label(surface, badge_text, (badge.x + 22, badge.y + 4), MARIO_GOLD, self.small_font)
            return

        if not show_panel:
            return

        panel = pg.Rect(12, top_y, 240, 156)
        draw_panel(surface, panel, body_alpha=236)
        self.label(surface, "开发者作弊", (panel.x + 14, panel.y + 11), MARIO_GOLD, self.font, shadow=True)
        self.label(surface, "[C]", (panel.right - 34, panel.y + 14), MUTED, self.retro_small)
        pg.draw.line(surface, NES_DIVIDER, (panel.x + 12, panel.y + 36), (panel.right - 12, panel.y + 36), 1)

        rows = (
            ("1", "无敌金身", "ON" if cheats["god_mode"] else "OFF", cheats["god_mode"]),
            ("2", "火力马里奥", "GET", False),
            ("3", "空中无限连跳", "ON" if cheats["air_jump"] else "OFF", cheats["air_jump"]),
            ("4", "跳关 1-1 / 1-2", "WARP", False),
        )
        y = panel.y + 44
        for key_txt, title, state_text, is_on in rows:
            draw_keycap(surface, self, panel.x + 14, y, key_txt, height=18)
            self.label(surface, title, (panel.x + 42, y), WHITE, self.small_font, shadow=True)
            col = MARIO_GOLD if is_on else MUTED
            tw = self.retro_small.size(state_text)[0]
            self.label(surface, state_text, (panel.right - tw - 16, y + 2), col, self.retro_small)
            y += 26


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
        _shade(surface, 184)
        panel = pg.Rect((surface.get_width() - 660) // 2, 18, 660, 526)
        draw_panel(surface, panel, body_alpha=240)

        title = "读取游戏存档" if self.load_only else "游戏暂停"
        sub = "LOAD GAME" if self.load_only else "PAUSE"
        overlay.label(surface, title, (panel.x + 22, panel.y + 14), WHITE, overlay.title_font, shadow=True)
        sw = overlay.retro_small.size(sub)[0]
        overlay.label(surface, sub, (panel.right - sw - 22, panel.y + 20), MUTED, overlay.retro_small)
        pg.draw.line(surface, NES_DIVIDER, (panel.x + 18, panel.y + 46), (panel.right - 18, panel.y + 46), 1)

        for index, slot in enumerate(self.slots):
            row = pg.Rect(panel.x + 20, panel.y + 56 + index * 128, panel.w - 40, 122)
            self.draw_slot(surface, overlay, row, slot, index == self.slot_index)

        x = panel.x + 20
        y = panel.y + 448
        for index, (_, label) in enumerate(self.actions):
            width = overlay.font.size(label)[0] + 34
            button = pg.Rect(x, y, width, 32)
            draw_nes_button(surface, button, label, overlay, selected=(index == self.action_index))
            x += width + 12

        guides = (("↑/↓", "选槽位"), ("Enter", "确认"), ("ESC", "返回")) if self.load_only else (
            ("↑/↓", "选槽位"), ("←/→", "选操作"), ("Enter", "确认"), ("ESC/P", "继续")
        )
        gx = panel.x + 20
        gy = panel.bottom - 32
        for k_txt, desc in guides:
            gx += draw_keycap(surface, overlay, gx, gy, k_txt, desc, height=18) + 16

    @staticmethod
    def draw_slot(surface, overlay, row, slot, selected):
        pg.draw.rect(surface, (28, 32, 46) if selected else (18, 21, 32), row)
        pg.draw.rect(surface, MARIO_GOLD if selected else NES_DIVIDER, row, 2 if selected else 1)
        preview = pg.Rect(row.x + 8, row.y + 5, 152, 112)
        if slot["thumbnail"] is not None:
            surface.blit(pg.transform.scale(slot["thumbnail"], preview.size), preview)
            pg.draw.rect(surface, NES_DIVIDER, preview, 1)
        else:
            pg.draw.rect(surface, NES_NAVY, preview)
            pg.draw.rect(surface, NES_DIVIDER, preview, 1)
            label = "空存档槽" if slot["status"] == "empty" else "无预览"
            overlay.label(
                surface,
                label,
                (preview.centerx - overlay.small_font.size(label)[0] // 2, preview.centery - 9),
                MUTED,
                overlay.small_font,
            )
        x, y = row.x + 176, row.y + 9
        world = c.WORLD_LABELS.get(slot["level_name"])
        title = f"槽位 {slot['slot_id']} · {world}" if world else f"槽位 {slot['slot_id']}"
        overlay.label(surface, title, (x, y), MARIO_GOLD if selected else WHITE)
        if slot["status"] != "saved":
            overlay.label(surface, "暂无存档" if slot["status"] == "empty" else "存档无法读取",
                          (x, y + 36), MUTED, overlay.small_font)
            return
        stamp = slot["saved_at"][:19].replace("T", " ")
        overlay.label(surface, stamp, (row.right - overlay.small_font.size(stamp)[0] - 14, y + 3),
                      MUTED, overlay.small_font)
        overlay.label(surface, f"分数 {slot['score']}     金币 {slot['coins']}     剩余时间 {slot['time']}",
                      (x, y + 31), WHITE, overlay.small_font)
        overlay.label(surface, f"关卡进度 {int(slot['progress'])}%", (x, y + 58), MUTED, overlay.small_font)
        track = pg.Rect(x, y + 84, row.right - x - 16, 8)
        pg.draw.rect(surface, (10, 12, 20), track)
        fill = track.copy()
        fill.width = round(track.width * slot["progress"] / 100)
        pg.draw.rect(surface, MARIO_GOLD if selected else (130, 140, 168), fill)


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
        _shade(surface, 160)
        panel = pg.Rect(0, 0, 444, 204)
        panel.center = surface.get_rect().center
        draw_panel(surface, panel, body_alpha=242)
        overlay.label(surface, f"覆盖槽位 {self.slot_id}？", (panel.x + 22, panel.y + 14),
                      MARIO_GOLD, overlay.title_font, shadow=True)
        pg.draw.line(surface, NES_DIVIDER, (panel.x + 18, panel.y + 46), (panel.right - 18, panel.y + 46), 1)
        overlay.label(surface, f"已有存档  {self.old_world}", (panel.x + 22, panel.y + 58), WHITE)
        overlay.label(surface, f"当前关卡  {self.current_world}", (panel.x + 22, panel.y + 84), MARIO_GOLD)
        for index, label in enumerate(("取消", "覆盖存档")):
            button = pg.Rect(panel.x + 22 + index * 124, panel.y + 122, 110, 32)
            draw_nes_button(surface, button, label, overlay, selected=(bool(index) == self.confirm_selected))
        gx = panel.x + 22
        for k_txt, desc in (("←/→", "选择"), ("Enter", "确认"), ("Esc", "取消")):
            gx += draw_keycap(surface, overlay, gx, panel.bottom - 32, k_txt, desc, height=18) + 14
