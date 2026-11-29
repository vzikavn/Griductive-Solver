"""Pygame GUI layout and interactive rendering loop for Griductive (Sunset Dark Theme).

Cleanly separates presentation and user input from `GameEngine` and `LogicAgent`.
Features:
- Borderless Windowed Fullscreen support (`pygame.NOFRAME` at desktop resolution via `F11` or `Alt+Enter`)
  plus Maximized / Resizable Windowed mode so Alt-Tab is instant and never locks the display
- Custom Character-by-Character Tracking (Letter-Spacing) Renderer for display font
  so glyphs never collide or look squished
- Sunset Gradient Background (Deep Violet -> Purple -> Magenta -> Coral Pink -> Coral -> Orange -> Warm Yellow)
- Original Griductive two-column layout that scales dynamically to any window resolution
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pygame

from agent import LogicAgent
from engine import GameEngine
from models import (
    Coordinate,
    HiddenStatus,
    PublicCellView,
    PublicKnowledgeState,
    RevealedStatus,
    VerdictResponseType,
)
from puzzle_loader import PuzzleLoader

# Column letters for alphanumeric grid labels (A1, B1, C1...)
COL_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G")


@dataclass(frozen=True, slots=True)
class SunsetPalette:
    """Sunset gradient palette and high-contrast card theme."""

    # 7 requested sunset gradient stops (top to bottom)
    deep_violet: tuple[int, int, int] = (28, 12, 58)
    purple: tuple[int, int, int] = (88, 24, 122)
    magenta: tuple[int, int, int] = (186, 30, 126)
    coral_pink: tuple[int, int, int] = (232, 74, 127)
    coral: tuple[int, int, int] = (247, 118, 98)
    orange: tuple[int, int, int] = (252, 158, 66)
    warm_yellow: tuple[int, int, int] = (255, 214, 92)

    # Card & surface colors (sleek dark cards matching the original game)
    card_unknown_bg: tuple[int, int, int] = (32, 24, 44)
    card_innocent_bg: tuple[int, int, int] = (26, 62, 54)
    card_criminal_bg: tuple[int, int, int] = (78, 24, 46)

    card_border_default: tuple[int, int, int] = (110, 88, 135)
    card_border_innocent: tuple[int, int, int] = (82, 214, 154)
    card_border_criminal: tuple[int, int, int] = (255, 92, 118)
    card_border_highlight: tuple[int, int, int] = (255, 214, 92)
    card_border_selected: tuple[int, int, int] = (255, 255, 255)

    # Typography colors
    text_white: tuple[int, int, int] = (255, 255, 255)
    text_black: tuple[int, int, int] = (14, 10, 22)
    text_muted: tuple[int, int, int] = (210, 198, 226)
    text_coord: tuple[int, int, int] = (185, 170, 205)

    # Button & pill surfaces
    pill_bg: tuple[int, int, int] = (28, 18, 42)
    pill_hover: tuple[int, int, int] = (58, 34, 82)
    pill_border: tuple[int, int, int] = (232, 74, 127)

    @property
    def gradient_stops(self) -> tuple[tuple[int, int, int], ...]:
        """Returns the ordered 7-stop sunset color gradient."""
        return (
            self.deep_violet,
            self.purple,
            self.magenta,
            self.coral_pink,
            self.coral,
            self.orange,
            self.warm_yellow,
        )


PALETTE = SunsetPalette()

# Procedural avatar color presets so every suspect has a distinct portrait
AVATAR_SKIN_TONES: tuple[tuple[int, int, int], ...] = (
    (242, 198, 168),
    (216, 162, 126),
    (168, 114, 84),
    (118, 76, 54),
    (248, 214, 188),
)
AVATAR_HAIR_COLORS: tuple[tuple[int, int, int], ...] = (
    (42, 32, 30),
    (224, 178, 84),
    (164, 78, 44),
    (82, 54, 42),
    (28, 26, 36),
)
AVATAR_SHIRT_COLORS: tuple[tuple[int, int, int], ...] = (
    (232, 74, 127),
    (66, 153, 225),
    (252, 158, 66),
    (159, 122, 234),
    (72, 187, 120),
    (237, 100, 166),
)


@dataclass(slots=True)
class UIButton:
    """Clickable pill button in the UI."""

    label: str
    rect: pygame.Rect
    callback: Callable[[], None]
    accent_color: tuple[int, int, int] = PALETTE.pill_border
    icon: str | None = None


class GriductiveGUI:
    """Interactive Pygame frontend for Griductive with Borderless Windowed Fullscreen support."""

    DEFAULT_WIDTH: int = 1280
    DEFAULT_HEIGHT: int = 840
    MIN_WIDTH: int = 960
    MIN_HEIGHT: int = 680
    FPS: int = 60

    AUTO_SOLVE_INTERVAL_MS: int = 350

    def __init__(
        self,
        engine: GameEngine,
        agent: LogicAgent,
        puzzle_paths: list[Path] | None = None,
        start_windowed_fullscreen: bool = False,
    ) -> None:
        self._engine: GameEngine = engine
        self._agent: LogicAgent = agent

        self._public_state: PublicKnowledgeState = self._engine.get_public_knowledge_state()
        self._agent.observe(self._public_state)

        self._selected_coord: Coordinate | None = None
        self._active_clue_owner: Coordinate | None = None
        self._highlighted_coords: frozenset[Coordinate] = frozenset()

        # Windowed Fullscreen (Borderless) vs Standard Resizable Window state
        self._win_w: int = self.DEFAULT_WIDTH
        self._win_h: int = self.DEFAULT_HEIGHT
        self._desktop_size: tuple[int, int] = (self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT)
        self._windowed_size: tuple[int, int] = (self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT)
        self._is_windowed_fullscreen: bool = start_windowed_fullscreen

        # Computed layout regions (updated dynamically on resize)
        self._left_panel_x: int = 56
        self._left_panel_w: int = 400
        self._grid_area_rect: pygame.Rect = pygame.Rect(490, 28, 680, 710)
        self._bottom_pills_y: int = 760

        self._cell_rects: dict[Coordinate, pygame.Rect] = {}
        self._control_pills: list[UIButton] = []
        self._window_mode_btn: UIButton | None = None
        self._quit_btn: UIButton | None = None
        self._running: bool = False

        # Pygame surfaces & fonts
        self._screen: pygame.Surface | None = None
        self._bg_surface: pygame.Surface | None = None
        self._font_logo: pygame.font.Font | None = None
        self._font_logo_compact: pygame.font.Font | None = None
        self._font_section: pygame.font.Font | None = None
        self._font_card_name: pygame.font.Font | None = None
        self._font_card_name_small: pygame.font.Font | None = None
        self._font_card_name_xs: pygame.font.Font | None = None
        self._font_card_prof: pygame.font.Font | None = None
        self._font_coord: pygame.font.Font | None = None
        self._font_badge: pygame.font.Font | None = None
        self._font_axis: pygame.font.Font | None = None
        self._font_clue: pygame.font.Font | None = None
        self._font_clue_med: pygame.font.Font | None = None
        self._font_clue_small: pygame.font.Font | None = None
        self._font_clue_xs: pygame.font.Font | None = None
        self._font_body: pygame.font.Font | None = None
        self._font_log: pygame.font.Font | None = None
        self._font_pill: pygame.font.Font | None = None

        # Puzzle loader & continuous Auto Solve state
        self._puzzle_paths: list[Path] = (
            list(puzzle_paths)
            if puzzle_paths is not None
            else PuzzleLoader.discover_puzzles()
        )
        self._current_puzzle_idx: int = 0
        self._auto_solving: bool = False
        self._last_auto_step_ms: int = 0
        
        # Persistent Verdict Log History (Max 3 lines)
        self._status_log: list[tuple[str, tuple[int, int, int]]] = [
            ("Welcome to Griductive. Logic engine initialized.", PALETTE.text_muted)
        ]
        
        # Transient UI State (Renders at the bottom of the box)
        self._transient_message: str = ""
        self._transient_color: tuple[int, int, int] = PALETTE.warm_yellow
        
        # Animation & Polish
        self._pulse_timers: dict[Coordinate, int] = {}
        
        # Architecture: Data-Driven Level Select
        self._show_level_select: bool = False
        self._level_buttons: list[UIButton] = []

        # Settings
        self._settings_btn: UIButton | None = None
        self._show_settings: bool = False
        self._settings_menu_btns: list[UIButton] = []

    def _load_font_family(
        self,
        disk_candidates: tuple[str, ...],
        sys_candidates: tuple[str, ...],
        size: int,
        bold: bool = False,
    ) -> pygame.font.Font:
        """Loads a font from bundled asset paths or the first available system font."""
        search_dirs = [
            Path.cwd(),
            Path(__file__).resolve().parent,
            Path(__file__).resolve().parent / "assets" / "fonts",
            Path(__file__).resolve().parent.parent / "assets" / "fonts",
        ]
        for folder in search_dirs:
            for fname in disk_candidates:
                fpath = folder / fname
                if fpath.is_file():
                    return pygame.font.Font(str(fpath), size)

        for sys_name in sys_candidates:
            matched = pygame.font.match_font(sys_name, bold=bold)
            if matched:
                return pygame.font.Font(matched, size)

        return pygame.font.SysFont(",".join(sys_candidates), size, bold=bold)

    def _load_display_font(self, size: int) -> pygame.font.Font:
        """Loads Pricedown Black (.ttf/.otf) from disk or system fonts without artificial bold fattening."""
        return self._load_font_family(
            disk_candidates=(
                "pricedown bl.otf",
                "pricedown bl.ttf",
                "Pricedown Black.ttf",
                "Pricedown Black.otf",
                "pricedown.ttf",
                "pricedown.otf",
            ),
            sys_candidates=("pricedownblack", "pricedown", "impact", "arialblack"),
            size=size,
            bold=False,
        )

    def _detect_desktop_resolution(self) -> tuple[int, int]:
        """Detects the primary monitor's native desktop resolution before creating the window."""
        desktop_sizes = pygame.display.get_desktop_sizes()
        if desktop_sizes:
            return desktop_sizes[0]
        info = pygame.display.Info()
        if info.current_w > 0 and info.current_h > 0:
            return (info.current_w, info.current_h)
        return (self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT)

    def _init_pygame(self) -> None:
        """Initializes Pygame in Borderless Windowed Fullscreen (or Resizable Window) mode."""
        pygame.init()
        pygame.display.set_caption(
            "Griductive — Logical Deduction Solver (F11: Windowed Fullscreen)"
        )

        self._desktop_size = self._detect_desktop_resolution()
        self._windowed_size = (
            max(self.MIN_WIDTH, int(self._desktop_size[0] * 0.85)),
            max(self.MIN_HEIGHT, int(self._desktop_size[1] * 0.85)),
        )

        # Load fonts (original display font + Roboto/Consolas for UI & smaller content)
        ui_sans = ("roboto", "segoeui", "dejavusans", "arial")
        ui_mono = ("consolas", "cascadiamono", "dejavusansmono", "couriernew")

        self._font_logo = self._load_display_font(52)
        self._font_logo_compact = self._load_display_font(42)
        self._font_section = self._load_display_font(22)
        self._font_card_name = self._load_display_font(21)
        self._font_card_name_small = self._load_display_font(17)
        self._font_card_name_xs = self._load_display_font(14)
        self._font_pill = self._load_font_family(
            ("Roboto-Bold.ttf",), ("robotobold", "segoeuisemibold", *ui_sans), 14, bold=True
        )

        self._font_card_prof = self._load_font_family(
            ("Roboto-Regular.ttf",), ui_sans, 12, bold=False
        )
        self._font_coord = self._load_font_family(
            ("Consolas.ttf",), ui_mono, 12, bold=True
        )
        self._font_badge = self._load_font_family(
            ("Consolas.ttf",), ui_mono, 10, bold=True
        )
        self._font_axis = self._load_font_family(
            ("Consolas.ttf",), ui_mono, 13, bold=True
        )
        self._font_clue = self._load_font_family(
            ("Roboto-Regular.ttf",), ui_sans, 15, bold=False
        )
        self._font_clue_med = self._load_font_family(
            ("Roboto-Regular.ttf",), ui_sans, 13, bold=False
        )
        self._font_clue_small = self._load_font_family(
            ("Roboto-Regular.ttf",), ui_sans, 11, bold=False
        )
        self._font_clue_xs = self._load_font_family(
            ("Roboto-Regular.ttf",), ui_sans, 10, bold=False
        )
        self._font_body = self._load_font_family(
            ("Roboto-Regular.ttf",), ui_sans, 14, bold=False
        )
        self._font_log = self._load_font_family(
            ("Roboto-Regular.ttf",), ui_sans, 13, bold=False
        )

        self._apply_window_mode()

    def _apply_window_mode(self) -> None:
        """Applies either Borderless Windowed Fullscreen (NOFRAME at desktop size) or Resizable Window."""
        if self._is_windowed_fullscreen:
            os.environ["SDL_VIDEO_WINDOW_POS"] = "0,0"
            dw, dh = self._desktop_size
            self._screen = pygame.display.set_mode((dw, dh), pygame.NOFRAME)
            self._on_window_resized(dw, dh)
        else:
            os.environ["SDL_VIDEO_CENTERED"] = "1"
            ww, wh = self._windowed_size
            self._screen = pygame.display.set_mode((ww, wh), pygame.RESIZABLE)
            self._on_window_resized(ww, wh)

    def toggle_windowed_fullscreen(self) -> None:
        """Toggles between Borderless Windowed Fullscreen and standard Resizable Window."""
        if not self._is_windowed_fullscreen:
            self._windowed_size = (self._win_w, self._win_h)
        self._is_windowed_fullscreen = not self._is_windowed_fullscreen
        self._apply_window_mode()

    def _on_window_resized(self, width: int, height: int) -> None:
        """Recalculates all responsive panel coordinates, gradient surface, and grid cards."""
        self._win_w = max(self.MIN_WIDTH, width)
        self._win_h = max(self.MIN_HEIGHT, height)

        max_content_w = min(self._win_w - 80, 1540)
        content_left = max(28, (self._win_w - max_content_w) // 2)

        self._left_panel_x = content_left
        self._left_panel_w = min(430, int(max_content_w * 0.34))

        grid_left = self._left_panel_x + self._left_panel_w + 40
        max_grid_right = self._win_w - 64
        avail_grid_w = min(max_content_w - self._left_panel_w - 40, max_grid_right - grid_left)
        avail_grid_h = self._win_h - 114

        grid_w = min(avail_grid_w, int(avail_grid_h * 1.05))
        grid_h = min(avail_grid_h, int(grid_w * 1.04))
        grid_x = grid_left + max(0, (avail_grid_w - grid_w) // 2)
        grid_y = max(24, (self._win_h - 76 - grid_h) // 2)

        self._grid_area_rect = pygame.Rect(grid_x, grid_y, grid_w, grid_h)
        self._bottom_pills_y = self._grid_area_rect.bottom + 18

        self._bg_surface = self._create_sunset_gradient_surface(self._win_w, self._win_h)
        self._build_control_pills()
        self._recompute_grid_layout()
        if self._show_level_select:
            self._build_level_buttons()
        if self._show_settings:
            self._build_settings_buttons()

    def _create_sunset_gradient_surface(self, width: int, height: int) -> pygame.Surface:
        """Pre-renders the 7-color sunset gradient at the current window resolution."""
        surf = pygame.Surface((width, height))
        stops = PALETTE.gradient_stops
        num_segments = len(stops) - 1

        for y in range(height):
            t = y / max(1, height - 1)
            seg_float = t * num_segments
            seg_idx = min(int(seg_float), num_segments - 1)
            local_t = seg_float - seg_idx

            c1 = stops[seg_idx]
            c2 = stops[seg_idx + 1]
            r = int(c1[0] + (c2[0] - c1[0]) * local_t)
            g = int(c1[1] + (c2[1] - c1[1]) * local_t)
            b = int(c1[2] + (c2[2] - c1[2]) * local_t)
            pygame.draw.line(surf, (r, g, b), (0, y), (width, y))

        veil = pygame.Surface((width, height), pygame.SRCALPHA)
        veil.fill((18, 8, 34, 85))
        surf.blit(veil, (0, 0))
        return surf

    def _draw_icon(self, icon_name: str, cx: int, cy: int, color: tuple[int, int, int]) -> None:
        """Draws simple, resolution-independent vector icons for UI buttons."""
        assert self._screen is not None
        if icon_name == "hamburger":
            for i in [-5, 0, 5]:
                pygame.draw.line(self._screen, color, (cx - 8, cy + i), (cx + 8, cy + i), 2)
        elif icon_name == "level":
            for i in [-4, 0, 4]:
                pygame.draw.line(self._screen, color, (cx - 6, cy + i), (cx + 6, cy + i), 2)
        elif icon_name == "restart":
            pygame.draw.arc(self._screen, color, (cx - 7, cy - 7, 14, 14), 0.5, 5.0, 2)
            pygame.draw.polygon(
                self._screen, color, [(cx + 3, cy - 7), (cx + 7, cy - 11), (cx + 7, cy - 3)]
            )
        elif icon_name == "hint":
            pygame.draw.circle(self._screen, color, (cx, cy - 3), 5, 2)
            pygame.draw.line(self._screen, color, (cx - 3, cy + 4), (cx + 3, cy + 4), 2)
            pygame.draw.line(self._screen, color, (cx - 2, cy + 7), (cx + 2, cy + 7), 2)
        elif icon_name == "auto":
            pygame.draw.polygon(
                self._screen, color, [(cx - 4, cy - 6), (cx - 4, cy + 6), (cx + 6, cy)]
            )
        elif icon_name == "pause":
            pygame.draw.rect(self._screen, color, (cx - 5, cy - 6, 3, 12), border_radius=1)
            pygame.draw.rect(self._screen, color, (cx + 2, cy - 6, 3, 12), border_radius=1)

    def _build_control_pills(self) -> None:
        """Builds the bottom control pills with icons and the top-right Settings hamburger."""
        labels_and_callbacks = [
            ("Choose level", self._on_load_clicked, PALETTE.coral_pink, "level"),
            ("Restart", self._on_restart_clicked, PALETTE.coral, "restart"),
            ("Hint", self._on_hint_clicked, PALETTE.warm_yellow, "hint"),
            ("Auto Solve", self._on_auto_solve_clicked, PALETTE.orange, "auto"),
        ]

        pill_h = 38
        gap = 10
        base_widths = [172, 130, 120, 148]
        raw_total_w = sum(base_widths) + (len(base_widths) - 1) * gap
        max_row_w = max(460, self._grid_area_rect.width)
        scale = min(1.0, max_row_w / raw_total_w)
        pill_widths = [max(96, int(w * scale)) for w in base_widths]
        total_w = sum(pill_widths) + (len(pill_widths) - 1) * gap
        start_x = max(self._left_panel_x + self._left_panel_w + 16, self._grid_area_rect.centerx - total_w // 2)

        self._control_pills = []
        curr_x = start_x
        for (label, cb, accent, icon), pw in zip(labels_and_callbacks, pill_widths):
            rect = pygame.Rect(curr_x, self._bottom_pills_y, pw, pill_h)
            self._control_pills.append(
                UIButton(label=label, rect=rect, callback=cb, accent_color=accent, icon=icon)
            )
            curr_x += pw + gap

        self._settings_btn = UIButton(
            label="",
            rect=pygame.Rect(self._win_w - 54, 16, 38, 38),
            callback=self._on_settings_clicked,
            accent_color=PALETTE.text_muted,
            icon="hamburger",
        )

    def _quit_game(self) -> None:
        """Cleanly stops the GUI loop."""
        self._running = False

    def _recompute_grid_layout(self) -> None:
        """Calculates clean card rectangles scaling dynamically based on grid size."""
        self._cell_rects.clear()
        n = self._public_state.grid_size
        gap = max(6, 22 - (n * 3))
        axis_x = 24
        axis_y = 22

        avail_w = self._grid_area_rect.width - axis_x - gap * (n - 1)
        avail_h = self._grid_area_rect.height - axis_y - gap * (n - 1)
        card_w = avail_w // n
        card_h = avail_h // n

        total_cards_w = card_w * n + gap * (n - 1)
        total_cards_h = card_h * n + gap * (n - 1)
        origin_x = self._grid_area_rect.x + axis_x + (avail_w - card_w * n) // 2
        origin_y = self._grid_area_rect.y + axis_y + (avail_h - card_h * n) // 2

        for r in range(n):
            for c in range(n):
                x = origin_x + c * (card_w + gap)
                y = origin_y + r * (card_h + gap)
                self._cell_rects[(r, c)] = pygame.Rect(x, y, card_w, card_h)

        # Keep bottom pills aligned just below the actual cards
        cards_bottom = origin_y + total_cards_h
        self._bottom_pills_y = min(self._win_h - 52, cards_bottom + 18)
        for pill in self._control_pills:
            pill.rect.y = self._bottom_pills_y
        _ = total_cards_w

    @staticmethod
    def _format_coord_label(coord: Coordinate) -> str:
        """Converts 0-based (row, col) into original Griductive format ('A1', 'B1', 'C4')."""
        r, c = coord
        col_letter = COL_LETTERS[c] if c < len(COL_LETTERS) else f"C{c + 1}"
        return f"{col_letter}{r + 1}"

    def _get_verdict_popup_rects(self, card_rect: pygame.Rect) -> tuple[pygame.Rect, pygame.Rect]:
        """Returns the (Innocent_Button_Rect, Criminal_Button_Rect) inside a selected card."""
        pad = 6 if card_rect.width < 130 else 8
        btn_h = 24 if card_rect.height < 130 else 28
        btn_w = (card_rect.width - pad * 3) // 2
        y = card_rect.bottom - btn_h - pad
        inn_rect = pygame.Rect(card_rect.x + pad, y, btn_w, btn_h)
        crim_rect = pygame.Rect(card_rect.x + pad * 2 + btn_w, y, btn_w, btn_h)
        return inn_rect, crim_rect

    def run(self) -> None:
        """Starts the main synchronous Pygame event and rendering loop."""
        self._init_pygame()
        clock = pygame.time.Clock()
        self._running = True

        while self._running:
            mouse_pos = pygame.mouse.get_pos()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_F11 or (
                        event.key == pygame.K_RETURN and (event.mod & pygame.KMOD_ALT)
                    ):
                        self.toggle_windowed_fullscreen()
                    elif event.key == pygame.K_ESCAPE:
                        if self._show_settings:
                            self._show_settings = False
                        elif self._show_level_select:
                            self._show_level_select = False
                        elif self._selected_coord is not None:
                            self._selected_coord = None
                        elif self._active_clue_owner is not None:
                            self._active_clue_owner = None
                            self._highlighted_coords = frozenset()
                            self._set_status("", log=False)
                        elif self._is_windowed_fullscreen:
                            self.toggle_windowed_fullscreen()
                elif event.type == pygame.VIDEORESIZE:
                    if not self._is_windowed_fullscreen:
                        self._on_window_resized(event.w, event.h)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self._handle_mouse_click(event.pos, event.button)

            if self._auto_solving:
                now_ms = pygame.time.get_ticks()
                if now_ms - self._last_auto_step_ms >= self.AUTO_SOLVE_INTERVAL_MS:
                    self._last_auto_step_ms = now_ms
                    self._execute_single_auto_solve_step()

            self._render_frame(mouse_pos)
            pygame.display.flip()
            clock.tick(self.FPS)

        pygame.quit()

    def _handle_mouse_click(self, pos: tuple[int, int], button: int) -> None:
        """Routes mouse clicks across window overlays, action pills, verdict popups, and cards."""
        if getattr(self, '_show_settings', False):
            if button == 1:
                for btn in self._settings_menu_btns:
                    if btn.rect.collidepoint(pos):
                        btn.callback()
                        return
                self._show_settings = False
            return
            
        if self._show_level_select:
            if button == 1:
                for btn in self._level_buttons:
                    if btn.rect.collidepoint(pos):
                        btn.callback()
                        return
                self._show_level_select = False
            return
            
        if button == 1:
            if hasattr(self, '_settings_btn') and self._settings_btn and self._settings_btn.rect.collidepoint(pos):
                self._settings_btn.callback()
                return

            for pill in self._control_pills:
                if pill.rect.collidepoint(pos):
                    pill.callback()
                    return

            if self._selected_coord is not None and self._selected_coord in self._cell_rects:
                sel_rect = self._cell_rects[self._selected_coord]
                inn_rect, crim_rect = self._get_verdict_popup_rects(sel_rect)
                if inn_rect.collidepoint(pos):
                    self._submit_selected_verdict(HiddenStatus.INNOCENT)
                    return
                if crim_rect.collidepoint(pos):
                    self._submit_selected_verdict(HiddenStatus.CRIMINAL)
                    return

        for coord, rect in self._cell_rects.items():
            if rect.collidepoint(pos):
                self._on_cell_clicked(coord, button)
                return

        self._selected_coord = None

    def _on_cell_clicked(self, coord: Coordinate, mouse_button: int) -> None:
        """Handles clicking a suspect card on the grid."""
        self._auto_solving = False 
        cell_view = self._public_state.get_cell(coord)
        label = self._format_coord_label(coord)

        if cell_view.revealed_status != RevealedStatus.UNKNOWN:
            self._selected_coord = None
            if self._active_clue_owner == coord:
                self._active_clue_owner = None
                self._highlighted_coords = frozenset()
                self._set_status("", log=False)
            elif cell_view.revealed_clue is not None:
                self._active_clue_owner = coord
                self._highlighted_coords = cell_view.revealed_clue.region.resolve_coordinates(
                    grid_size=self._public_state.grid_size,
                    owner_coord=coord,
                )
                self._set_status(
                    f"{cell_view.name} ({label}): \"{cell_view.revealed_clue.text}\"",
                    PALETTE.warm_yellow,
                    log=False
                )
            return

        if mouse_button == 3:
            self._selected_coord = coord
            self._submit_selected_verdict(HiddenStatus.CRIMINAL)
        else:
            if self._selected_coord == coord:
                self._selected_coord = None
                self._set_status("", log=False)
            else:
                self._selected_coord = coord
                self._set_status("", log=False)

    def _submit_selected_verdict(self, proposed_status: HiddenStatus) -> None:
        """Submits a verdict for the selected suspect to GameEngine."""
        if self._selected_coord is None:
            return

        target = self._selected_coord
        try:
            result = self._engine.submit_verdict(target, proposed_status)
        except NotImplementedError as exc:
            self._set_status(f"NOT_PROVABLE (Solver placeholder: {exc})", PALETTE.warm_yellow, log=True)
            return

        self._public_state = result.public_state
        self._agent.observe(self._public_state)

        match result.response_type:
            case VerdictResponseType.ACCEPTED:
                color = PALETTE.card_border_innocent
                self._pulse_timers[target] = pygame.time.get_ticks()
                self._selected_coord = None
            case VerdictResponseType.NOT_PROVABLE:
                color = PALETTE.warm_yellow
            case VerdictResponseType.CONTRADICTED:
                color = PALETTE.card_border_criminal
            case VerdictResponseType.ALREADY_REVEALED:
                color = PALETTE.text_muted

        self._set_status(result.message, color, log=True)

    def _on_load_clicked(self) -> None:
        """Toggles the data-driven level selection overlay."""
        self._auto_solving = False
        self._show_level_select = not self._show_level_select
        
        if self._show_level_select:
            self._build_level_buttons()
            
    @staticmethod
    def _format_level_label(stem: str) -> str:
        """Formats puzzle filenames like 'level_01_3x3' into 'Level 01 (3x3)'."""
        parts = stem.split("_")
        if len(parts) == 3 and parts[0].lower() == "level":
            return f"Level {parts[1]} ({parts[2]})"
        return stem.replace("_", " ").title()

    def _get_level_modal_rect(self) -> pygame.Rect:
        """Returns the centered rectangle for the puzzle selection modal."""
        modal_w, modal_h = 620, 556
        return pygame.Rect(
            (self._win_w - modal_w) // 2,
            (self._win_h - modal_h) // 2,
            modal_w,
            modal_h,
        )

    def _build_level_buttons(self) -> None:
        """Dynamically generates buttons based on discovered JSON puzzle files."""
        self._level_buttons.clear()
        modal_rect = self._get_level_modal_rect()
        start_x = modal_rect.x + 38
        start_y = modal_rect.y + 98

        btn_w, btn_h = 172, 40
        gap = 12

        def make_callback(path: Path | None, size: int = 4) -> Callable[[], None]:
            def callback() -> None:
                if path is not None:
                    puzzle = PuzzleLoader.load_from_json(path)
                    msg = f"Loaded '{puzzle.puzzle_id}' ({path.stem})."
                else:
                    puzzle = GameEngine.create_sample_puzzle(grid_size=size)
                    msg = f"Loaded Fallback {size}x{size}."

                self._public_state = self._engine.load_puzzle(puzzle)
                self._agent.reset_session()
                self._agent.observe(self._public_state)
                self._selected_coord = None
                self._active_clue_owner = None
                self._highlighted_coords = frozenset()
                self._pulse_timers.clear()
                self._transient_message = ""
                self._recompute_grid_layout()
                self._set_status(msg, PALETTE.card_border_innocent, log=True)
                self._show_level_select = False

            return callback

        col, row = 0, 0
        for idx, path in enumerate(self._puzzle_paths):
            rect = pygame.Rect(
                start_x + col * (btn_w + gap),
                start_y + row * (btn_h + gap),
                btn_w,
                btn_h,
            )
            is_current = idx == self._current_puzzle_idx and self._engine.puzzle_id != "none"
            # Also check stem match for accuracy
            accent = PALETTE.warm_yellow if is_current else PALETTE.coral_pink

            def indexed_callback(p: Path = path, i: int = idx) -> None:
                self._current_puzzle_idx = i
                make_callback(p)()

            self._level_buttons.append(
                UIButton(
                    label=self._format_level_label(path.stem),
                    rect=rect,
                    callback=indexed_callback,
                    accent_color=accent,
                )
            )
            row += 1
            if row > 6:
                row = 0
                col += 1

        if not self._puzzle_paths:
            for i, size in enumerate([3, 4, 5, 6]):
                rect = pygame.Rect(start_x, start_y + i * (btn_h + gap), btn_w, btn_h)
                self._level_buttons.append(
                    UIButton(
                        label=f"Fallback {size}x{size}",
                        rect=rect,
                        callback=make_callback(None, size),
                        accent_color=PALETTE.warm_yellow,
                    )
                )

        close_rect = pygame.Rect(
            modal_rect.centerx - 70, modal_rect.bottom - 56, 140, 36
        )
        self._level_buttons.append(
            UIButton(
                label="Close (ESC)",
                rect=close_rect,
                callback=lambda: setattr(self, "_show_level_select", False),
                accent_color=PALETTE.text_muted,
            )
        )

    def _on_restart_clicked(self) -> None:
        """Resets the current puzzle to its starting state."""
        self._auto_solving = False
        self._public_state = self._engine.restart_puzzle()
        self._agent.reset_session()
        self._agent.observe(self._public_state)
        self._selected_coord = None
        self._active_clue_owner = None
        self._highlighted_coords = frozenset()
        self._pulse_timers.clear()
        self._transient_message = ""
        self._set_status("Scenario restarted.", PALETTE.text_white, log=True)

    def _on_hint_clicked(self) -> None:
        """Queries LogicAgent for a hint without revealing the deduced solution."""
        try:
            move = self._agent.get_hint()
        except NotImplementedError as exc:
            self._set_status(f"Hint placeholder: {exc}", PALETTE.warm_yellow, log=True)
            return

        if move is None:
            self._set_status("No forced move found by LogicAgent.", PALETTE.warm_yellow, log=True)
        else:
            self._selected_coord = move.coord
            label = self._format_coord_label(move.coord)
            
            self._set_status(
                f"HINT: A verdict can be logically deduced for suspect {label}.",
                PALETTE.warm_yellow,
                log=True
            )

    def _on_auto_solve_clicked(self) -> None:
        """Toggles continuous timer-based Auto Solve ON or OFF."""
        if self._engine.is_solved:
            self._auto_solving = False
            self._set_status(
                "Puzzle is already completely solved!", PALETTE.card_border_innocent, log=True
            )
            return

        self._auto_solving = not self._auto_solving
        if self._auto_solving:
            self._last_auto_step_ms = 0
            self._set_status(
                "Auto Solve started... (Click again to pause)", PALETTE.orange, log=True
            )
        else:
            self._set_status("Auto Solve paused.", PALETTE.warm_yellow, log=True)

    def _execute_single_auto_solve_step(self) -> None:
        """Executes one deterministic deduction step for the Auto Solve timer loop."""
        if self._engine.is_solved:
            self._auto_solving = False
            self._set_status(
                "Auto Solve complete! All characters proved.",
                PALETTE.card_border_innocent,
                log=True
            )
            return

        try:
            move = self._agent.compute_next_auto_solve_step()
        except NotImplementedError as exc:
            self._auto_solving = False
            self._set_status(f"Auto Solve stopped ({exc})", PALETTE.warm_yellow, log=True)
            return

        if move is None:
            self._auto_solving = False
            self._set_status(
                "Auto Solve stopped: No forced deductions available.",
                PALETTE.warm_yellow,
                log=True
            )
            return

        self._selected_coord = move.coord
        self._submit_selected_verdict(move.proved_status)

        revealed_cell = self._public_state.get_cell(move.coord)
        clue_text = (
            revealed_cell.revealed_clue.text if revealed_cell.revealed_clue else None
        )
        self._agent.record_accepted_move(move, clue_text)

        if self._engine.is_solved:
            self._auto_solving = False
            self._set_status(
                "Auto Solve complete! All characters proved.",
                PALETTE.card_border_innocent,
                log=True
            )

    def _set_status(
        self,
        message: str,
        color: tuple[int, int, int] = PALETTE.text_white,
        log: bool = True
    ) -> None:
        """Updates feedback. If log=True, records it in the history."""
        if log:
            self._status_log.append((message, color))
            if len(self._status_log) > 5:
                self._status_log.pop(0)
            self._transient_message = ""
        else:
            self._transient_message = message
            self._transient_color = color

    def _measure_spaced_text_width(
        self,
        text: str,
        font: pygame.font.Font,
        letter_spacing: int = 3,
    ) -> int:
        """Returns the exact rendered pixel width of spaced display text."""
        if not text:
            return 0
        widths = [font.size(ch)[0] for ch in text]
        return sum(widths) + max(0, len(widths) - 1) * letter_spacing

    @staticmethod
    def _wrap_text_lines(
        text: str,
        font: pygame.font.Font,
        max_width: int,
    ) -> list[str]:
        """Splits text into word-wrapped lines fitting within max_width."""
        words = text.split(" ")
        lines: list[str] = []
        current_line = ""

        for word in words:
            test_line = f"{current_line} {word}".strip()
            if font.size(test_line)[0] <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)
        return lines

    def _render_spaced_text(
        self,
        text: str,
        font: pygame.font.Font,
        pos: tuple[int, int],
        fg_color: tuple[int, int, int] = PALETTE.text_white,
        shadow_color: tuple[int, int, int] = PALETTE.text_black,
        shadow_offset: int = 2,
        letter_spacing: int = 3,
        center: bool = False,
    ) -> pygame.Rect:
        """Renders display text character-by-character with explicit letter-spacing (tracking)."""
        assert self._screen is not None
        if not text:
            return pygame.Rect(pos[0], pos[1], 0, 0)

        fg_glyphs = [font.render(ch, True, fg_color) for ch in text]
        sh_glyphs = [font.render(ch, True, shadow_color) for ch in text]

        total_w = (
            sum(g.get_width() for g in fg_glyphs)
            + max(0, len(fg_glyphs) - 1) * letter_spacing
        )
        max_h = max(g.get_height() for g in fg_glyphs)

        if center:
            start_x = pos[0] - total_w // 2
            start_y = pos[1] - max_h // 2
        else:
            start_x, start_y = pos

        curr_x = start_x
        for sh_surf, fg_surf in zip(sh_glyphs, fg_glyphs):
            self._screen.blit(sh_surf, (curr_x + shadow_offset, start_y + shadow_offset))
            curr_x += fg_surf.get_width() + letter_spacing

        curr_x = start_x
        for fg_surf in fg_glyphs:
            self._screen.blit(fg_surf, (curr_x, start_y))
            curr_x += fg_surf.get_width() + letter_spacing

        return pygame.Rect(start_x, start_y, total_w, max_h)

    def _render_frame(self, mouse_pos: tuple[int, int]) -> None:
        """Renders the full UI, including axis headers, cards, pills, and modals."""
        assert self._screen is not None
        assert self._bg_surface is not None

        self._screen.blit(self._bg_surface, (0, 0))
        self._render_left_info_panel()
        self._render_grid_axes()

        for coord, rect in self._cell_rects.items():
            cell_view = self._public_state.get_cell(coord)
            self._render_suspect_card(cell_view, rect, mouse_pos)

        self._render_bottom_pills(mouse_pos)

        if self._settings_btn is not None:
            is_hovered = self._settings_btn.rect.collidepoint(mouse_pos)
            bg = PALETTE.pill_hover if is_hovered else PALETTE.pill_bg
            pygame.draw.rect(self._screen, bg, self._settings_btn.rect, border_radius=20)
            pygame.draw.rect(
                self._screen,
                self._settings_btn.accent_color,
                self._settings_btn.rect,
                width=2,
                border_radius=20,
            )
            self._draw_icon(
                "hamburger",
                self._settings_btn.rect.centerx,
                self._settings_btn.rect.centery,
                PALETTE.text_white,
            )

        if self._show_level_select:
            self._render_level_select_overlay(mouse_pos)

        if self._show_settings:
            self._render_settings_overlay(mouse_pos)

    def _render_grid_axes(self) -> None:
        """Renders crisp Column (A, B, C...) and Row (1, 2, 3...) headers around the grid."""
        assert self._screen is not None
        assert self._font_axis is not None
        n = self._public_state.grid_size
        active_rows = {coord[0] for coord in self._highlighted_coords}
        active_cols = {coord[1] for coord in self._highlighted_coords}

        for c in range(n):
            top_rect = self._cell_rects.get((0, c))
            if top_rect is None:
                continue
            col_label = COL_LETTERS[c] if c < len(COL_LETTERS) else f"C{c + 1}"
            color = PALETTE.warm_yellow if c in active_cols else PALETTE.text_coord
            surf = self._font_axis.render(col_label, True, color)
            self._screen.blit(surf, surf.get_rect(center=(top_rect.centerx, top_rect.y - 12)))

        for r in range(n):
            left_rect = self._cell_rects.get((r, 0))
            if left_rect is None:
                continue
            row_label = str(r + 1)
            color = PALETTE.warm_yellow if r in active_rows else PALETTE.text_coord
            surf = self._font_axis.render(row_label, True, color)
            self._screen.blit(surf, surf.get_rect(center=(left_rect.x - 13, left_rect.centery)))

    def _render_left_info_panel(self) -> None:
        """Renders the left branding, puzzle progress, rules, active clue spotlight, and log."""
        assert self._screen is not None
        assert self._font_logo is not None
        assert self._font_logo_compact is not None
        assert self._font_section is not None
        assert self._font_card_name_small is not None
        assert self._font_coord is not None
        assert self._font_badge is not None
        assert self._font_body is not None
        assert self._font_log is not None

        x = self._left_panel_x
        panel_w = self._left_panel_w - 8
        y = max(24, (self._win_h - 564) // 2)

        # Brand title
        logo_font = self._font_logo if self._left_panel_w >= 350 else self._font_logo_compact
        self._draw_detective_icon(x + 22, y + 28)
        self._render_spaced_text(
            "Griductive",
            logo_font,
            (x + 54, y + (0 if logo_font is self._font_logo else 5)),
            fg_color=PALETTE.text_white,
            shadow_color=PALETTE.magenta,
            shadow_offset=3,
            letter_spacing=3 if logo_font is self._font_logo else 2,
        )

        # Level badge & solved progress bar
        total_cells = len(self._public_state.cells)
        solved_cells = sum(
            1
            for c in self._public_state.cells.values()
            if c.revealed_status != RevealedStatus.UNKNOWN
        )
        difficulty_colors = {
            3: (82, 214, 154),
            4: (255, 214, 92),
            5: (252, 158, 66),
            6: (255, 92, 118),
        }
        level_color = difficulty_colors.get(self._public_state.grid_size, PALETTE.text_white)
        level_name = self._engine.puzzle_id.replace("_", " ").upper()
        if len(level_name) > 18:
            level_name = level_name[:15] + "..."

        lvl_lbl = self._font_coord.render("LEVEL", True, PALETTE.text_muted)
        lvl_name_surf = self._font_coord.render(level_name, True, level_color)
        self._screen.blit(lvl_lbl, (x, y + 70))
        self._screen.blit(lvl_name_surf, (x + 48, y + 70))

        if self._engine.is_solved:
            prog_text = "SOLVED!"
            prog_color = PALETTE.card_border_innocent
        else:
            prog_text = f"{solved_cells}/{total_cells} REVEALED"
            if self._public_state.total_criminals is not None:
                prog_text += f"  •  {self._public_state.total_criminals} CRIM"
            prog_color = PALETTE.text_white

        prog_surf = self._font_badge.render(prog_text, True, prog_color)
        self._screen.blit(prog_surf, prog_surf.get_rect(topright=(x + panel_w, y + 72)))

        # Progress bar
        bar_rect = pygame.Rect(x, y + 92, panel_w, 6)
        pygame.draw.rect(self._screen, PALETTE.pill_bg, bar_rect, border_radius=3)
        if total_cells > 0 and solved_cells > 0:
            fill_w = max(6, int(bar_rect.width * (solved_cells / total_cells)))
            fill_color = (
                PALETTE.card_border_innocent if self._engine.is_solved else PALETTE.coral_pink
            )
            pygame.draw.rect(
                self._screen,
                fill_color,
                pygame.Rect(bar_rect.x, bar_rect.y, fill_w, bar_rect.height),
                border_radius=3,
            )

        # HOW TO PLAY panel (dynamically sized to wrapped rules)
        rule_font = self._font_body if panel_w >= 350 else self._font_log
        rules = [
            "Every person is criminal or innocent, and every clue is true.",
            "• Tap a suspect to call them criminal or innocent.",
            "• A right call reveals their role and clue while keeping their portrait.",
            "• Only call what the clues prove.",
            "• Click any revealed card to spotlight its clue region.",
        ]
        wrapped_rules: list[tuple[list[str], tuple[int, int, int]]] = []
        rules_h = 0
        line_h = rule_font.get_linesize()
        for idx, line in enumerate(rules):
            col = PALETTE.text_white if idx == 0 else PALETTE.text_muted
            lines = self._wrap_text_lines(line, rule_font, panel_w - 30)
            wrapped_rules.append((lines, col))
            rules_h += len(lines) * line_h + (8 if idx == 0 else 5)

        how_to_rect = pygame.Rect(x, y + 108, panel_w, 48 + rules_h)
        panel_surf = pygame.Surface((how_to_rect.width, how_to_rect.height), pygame.SRCALPHA)
        pygame.draw.rect(
            panel_surf, (*PALETTE.card_unknown_bg, 215), panel_surf.get_rect(), border_radius=12
        )
        self._screen.blit(panel_surf, how_to_rect.topleft)
        pygame.draw.rect(
            self._screen, PALETTE.card_border_default, how_to_rect, width=1, border_radius=12
        )

        self._render_spaced_text(
            "HOW TO PLAY",
            self._font_section,
            (how_to_rect.x + 14, how_to_rect.y + 12),
            fg_color=PALETTE.warm_yellow,
            shadow_offset=2,
            letter_spacing=3,
        )

        ry = how_to_rect.y + 42
        for idx, (lines, col) in enumerate(wrapped_rules):
            for text_line in lines:
                surf = rule_font.render(text_line, True, col)
                self._screen.blit(surf, (how_to_rect.x + 14, ry))
                ry += line_h
            ry += 8 if idx == 0 else 5

        # Dedicated Active Clue Spotlight banner (never overlaps Verdict Log)
        spot_y = how_to_rect.bottom + 10
        spot_rect = pygame.Rect(x, spot_y, panel_w, 58)
        pygame.draw.rect(self._screen, PALETTE.pill_bg, spot_rect, border_radius=10)
        spot_border = PALETTE.warm_yellow if self._transient_message else PALETTE.card_border_default
        pygame.draw.rect(self._screen, spot_border, spot_rect, width=1, border_radius=10)

        spot_title = "ACTIVE CLUE" if self._transient_message else "SPOTLIGHT"
        spot_title_col = PALETTE.warm_yellow if self._transient_message else PALETTE.text_coord
        self._screen.blit(
            self._font_badge.render(spot_title, True, spot_title_col),
            (spot_rect.x + 12, spot_rect.y + 7),
        )
        spot_text = (
            self._transient_message
            if self._transient_message
            else "Click a revealed suspect to highlight their clue region."
        )
        spot_col = self._transient_color if self._transient_message else PALETTE.text_muted
        spot_lines = self._wrap_text_lines(spot_text, self._font_log, spot_rect.width - 24)[:2]
        sy = spot_rect.y + 22
        for s_line in spot_lines:
            self._screen.blit(self._font_log.render(s_line, True, spot_col), (spot_rect.x + 12, sy))
            sy += self._font_log.get_linesize()

        # VERDICT LOG (properly wrapped and clipped inside box)
        log_top = spot_rect.bottom + 10
        status_h = max(116, min(160, (y + 564) - log_top))
        status_box = pygame.Rect(x, log_top, panel_w, status_h)
        pygame.draw.rect(self._screen, PALETTE.pill_bg, status_box, border_radius=12)
        pygame.draw.rect(
            self._screen, PALETTE.card_border_default, status_box, width=2, border_radius=12
        )

        self._render_spaced_text(
            "VERDICT LOG",
            self._font_card_name_small,
            (status_box.x + 14, status_box.y + 9),
            fg_color=PALETTE.text_white,
            shadow_offset=1,
            letter_spacing=2,
        )

        log_inner = pygame.Rect(
            status_box.x + 12,
            status_box.y + 32,
            status_box.width - 24,
            status_box.height - 40,
        )
        rendered_entries: list[tuple[str, tuple[int, int, int]]] = []
        for msg, color in self._status_log:
            for wrapped_line in self._wrap_text_lines(msg, self._font_log, log_inner.width):
                rendered_entries.append((wrapped_line, color))

        log_line_h = self._font_log.get_linesize()
        max_visible_lines = max(1, log_inner.height // log_line_h)
        visible_entries = rendered_entries[-max_visible_lines:]

        prev_clip = self._screen.get_clip()
        self._screen.set_clip(log_inner)
        log_y = log_inner.y
        for line_text, color in visible_entries:
            surf = self._font_log.render(line_text, True, color)
            self._screen.blit(surf, (log_inner.x, log_y))
            log_y += log_line_h
        self._screen.set_clip(prev_clip)

    def _draw_detective_icon(self, cx: int, cy: int) -> None:
        """Draws a sleek fedora detective silhouette icon beside the Griductive title."""
        assert self._screen is not None
        pygame.draw.polygon(
            self._screen,
            PALETTE.text_black,
            [(cx - 18, cy + 18), (cx + 18, cy + 18), (cx + 12, cy + 4), (cx - 12, cy + 4)],
        )
        pygame.draw.circle(self._screen, PALETTE.text_black, (cx, cy - 4), 8)
        pygame.draw.ellipse(self._screen, PALETTE.text_black, (cx - 16, cy - 14, 32, 7))
        pygame.draw.polygon(
            self._screen,
            PALETTE.text_black,
            [(cx - 10, cy - 12), (cx + 10, cy - 12), (cx + 7, cy - 22), (cx - 7, cy - 22)],
        )
        pygame.draw.line(
            self._screen, PALETTE.coral_pink, (cx - 8, cy - 13), (cx + 8, cy - 13), width=2
        )

    def _draw_suspect_avatar(
        self,
        coord: Coordinate,
        center_x: int,
        center_y: int,
        scale: float = 1.0,
        target_surface: pygame.Surface | None = None,
    ) -> None:
        """Draws a clean stylized flat-vector character avatar matching the original game's portraits."""
        surf = target_surface if target_surface is not None else self._screen
        assert surf is not None
        seed = coord[0] * 7 + coord[1] * 13
        skin = AVATAR_SKIN_TONES[seed % len(AVATAR_SKIN_TONES)]
        hair = AVATAR_HAIR_COLORS[(seed * 3) % len(AVATAR_HAIR_COLORS)]
        shirt = AVATAR_SHIRT_COLORS[(seed * 5) % len(AVATAR_SHIRT_COLORS)]

        head_r = max(5, int(15 * scale))
        shoulder_w = max(12, int(34 * scale))
        shoulder_h = max(7, int(16 * scale))

        shoulder_rect = pygame.Rect(
            center_x - shoulder_w // 2,
            center_y + int(6 * scale),
            shoulder_w,
            shoulder_h,
        )
        pygame.draw.rect(
            surf,
            shirt,
            shoulder_rect,
            border_top_left_radius=max(3, int(10 * scale)),
            border_top_right_radius=max(3, int(10 * scale)),
        )

        pygame.draw.circle(
            surf,
            hair,
            (center_x, center_y - int(7 * scale)),
            head_r + max(1, int(2 * scale)),
        )
        pygame.draw.circle(
            surf,
            skin,
            (center_x, center_y - int(4 * scale)),
            head_r,
        )

        arc_rect = pygame.Rect(
            center_x - head_r,
            center_y - int(4 * scale) - head_r,
            head_r * 2,
            head_r,
        )
        pygame.draw.rect(
            surf,
            hair,
            arc_rect,
            border_top_left_radius=head_r,
            border_top_right_radius=head_r,
        )

        eye_offset_x = max(2, int(5 * scale))
        eye_y = center_y - int(4 * scale)
        eye_r = max(1, int(2 * scale))
        pygame.draw.circle(surf, PALETTE.text_black, (center_x - eye_offset_x, eye_y), eye_r)
        pygame.draw.circle(surf, PALETTE.text_black, (center_x + eye_offset_x, eye_y), eye_r)

    def _draw_suspect_avatar_medallion(
        self,
        coord: Coordinate,
        center_x: int,
        center_y: int,
        radius: int,
        ring_color: tuple[int, int, int],
        bg_color: tuple[int, int, int] = (20, 14, 32),
    ) -> None:
        """Draws a suspect avatar clipped cleanly inside a circular portrait medallion."""
        assert self._screen is not None
        diam = radius * 2
        avatar_surf = pygame.Surface((diam, diam), pygame.SRCALPHA)
        pygame.draw.circle(avatar_surf, (*bg_color, 255), (radius, radius), radius - 1)

        scale = radius / 21.0
        self._draw_suspect_avatar(
            coord=coord,
            center_x=radius,
            center_y=radius + max(1, int(radius * 0.08)),
            scale=scale,
            target_surface=avatar_surf,
        )

        mask_surf = pygame.Surface((diam, diam), pygame.SRCALPHA)
        pygame.draw.circle(mask_surf, (255, 255, 255, 255), (radius, radius), radius - 1)
        avatar_surf.blit(mask_surf, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)

        self._screen.blit(avatar_surf, (center_x - radius, center_y - radius))
        pygame.draw.circle(
            self._screen, ring_color, (center_x, center_y), radius, width=2
        )

    def _pick_card_name_font(
        self,
        name: str,
        max_width: int,
        letter_spacing: int,
        allow_large: bool = True,
    ) -> pygame.font.Font:
        """Selects the largest display font that fits the suspect name inside max_width."""
        assert self._font_card_name is not None
        assert self._font_card_name_small is not None
        assert self._font_card_name_xs is not None
        assert self._font_pill is not None

        candidates: list[pygame.font.Font] = []
        if allow_large:
            candidates.append(self._font_card_name)
        candidates.extend([self._font_card_name_small, self._font_card_name_xs])
        for font in candidates:
            if self._measure_spaced_text_width(name, font, letter_spacing) <= max_width:
                return font
        return self._font_pill

    def _render_suspect_card(
        self,
        cell: PublicCellView,
        rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> None:
        """Renders either a face-down suspect card or a revealed card keeping name & avatar."""
        assert self._screen is not None
        assert self._font_coord is not None

        is_hovered = rect.collidepoint(mouse_pos)
        is_revealed = cell.revealed_status != RevealedStatus.UNKNOWN
        is_active_owner = cell.coord == self._active_clue_owner

        match cell.revealed_status:
            case RevealedStatus.UNKNOWN:
                bg_color = PALETTE.card_unknown_bg
                border_color = PALETTE.text_muted if is_hovered else PALETTE.card_border_default
                border_w = 2 if is_hovered else 1
            case RevealedStatus.INNOCENT:
                bg_color = PALETTE.card_innocent_bg
                border_color = PALETTE.card_border_innocent
                border_w = 2
            case RevealedStatus.CRIMINAL:
                bg_color = PALETTE.card_criminal_bg
                border_color = PALETTE.card_border_criminal
                border_w = 2

        if cell.coord in self._highlighted_coords:
            highlight_rect = rect.inflate(10, 10)
            pygame.draw.rect(self._screen, PALETTE.coral_pink, highlight_rect, border_radius=15)
            border_color = PALETTE.card_border_highlight
            border_w = 3
        elif is_active_owner:
            owner_halo = rect.inflate(8, 8)
            pygame.draw.rect(self._screen, PALETTE.warm_yellow, owner_halo, width=2, border_radius=15)
            border_color = PALETTE.warm_yellow
            border_w = 3
        elif cell.coord == self._selected_coord:
            border_color = PALETTE.card_border_selected
            border_w = 3
        elif is_revealed and is_hovered and cell.revealed_clue is not None:
            border_w = 3

        pygame.draw.rect(self._screen, bg_color, rect, border_radius=12)
        pygame.draw.rect(self._screen, border_color, rect, width=border_w, border_radius=12)

        coord_label = self._format_coord_label(cell.coord)
        coord_surf = self._font_coord.render(coord_label, True, PALETTE.text_coord)
        self._screen.blit(coord_surf, (rect.x + 9, rect.y + 6))

        if not is_revealed:
            self._render_unrevealed_card(cell, rect, mouse_pos)
        else:
            self._render_revealed_card(cell, rect, is_active_owner)

        # Render Expanding Pulse Effect for Newly Accepted Moves
        if cell.coord in self._pulse_timers:
            elapsed = pygame.time.get_ticks() - self._pulse_timers[cell.coord]
            duration_ms = 450
            if elapsed < duration_ms:
                progress = elapsed / duration_ms
                expansion = int(35 * progress)
                pulse_rect = rect.inflate(expansion, expansion)
                alpha = int(255 * (1.0 - progress))

                pulse_surf = pygame.Surface(pulse_rect.size, pygame.SRCALPHA)
                pygame.draw.rect(
                    pulse_surf,
                    (*border_color[:3], alpha),
                    pulse_surf.get_rect(),
                    width=3,
                    border_radius=12,
                )
                self._screen.blit(pulse_surf, pulse_rect.topleft)

    def _render_unrevealed_card(
        self,
        cell: PublicCellView,
        rect: pygame.Rect,
        mouse_pos: tuple[int, int],
    ) -> None:
        """Renders an unrevealed suspect card with scaled portrait, name, profession, and buttons."""
        assert self._screen is not None
        assert self._font_card_prof is not None
        assert self._font_coord is not None
        assert self._font_badge is not None

        is_sel = cell.coord == self._selected_coord
        medallion_r = max(16, min(32, int(rect.height * (0.16 if is_sel else 0.21))))
        avatar_cy = rect.y + int(rect.height * (0.31 if is_sel else 0.37))

        ring_col = PALETTE.card_border_selected if is_sel else PALETTE.card_border_default
        self._draw_suspect_avatar_medallion(
            coord=cell.coord,
            center_x=rect.centerx,
            center_y=avatar_cy,
            radius=medallion_r,
            ring_color=ring_col,
            bg_color=(22, 16, 34),
        )

        name_y = avatar_cy + medallion_r + (12 if rect.height < 125 else 16)
        spacing = 2 if rect.width < 130 else 3
        name_font = self._pick_card_name_font(
            cell.name,
            max_width=rect.width - 16,
            letter_spacing=spacing,
            allow_large=rect.height >= 145,
        )
        self._render_spaced_text(
            cell.name,
            name_font,
            (rect.centerx, name_y),
            fg_color=PALETTE.text_white,
            shadow_color=PALETTE.text_black,
            shadow_offset=2,
            letter_spacing=spacing,
            center=True,
        )

        if not is_sel and rect.height >= 115:
            prof_surf = self._font_card_prof.render(cell.profession, True, PALETTE.text_muted)
            prof_y = min(rect.bottom - 12, name_y + (18 if rect.height < 145 else 22))
            self._screen.blit(prof_surf, prof_surf.get_rect(center=(rect.centerx, prof_y)))

        if is_sel:
            inn_rect, crim_rect = self._get_verdict_popup_rects(rect)
            compact = inn_rect.width < 72
            btn_font = self._font_badge if compact else self._font_coord
            labels = (
                (inn_rect, "INNO" if compact else "INNOCENT", PALETTE.card_border_innocent),
                (crim_rect, "CRIM" if compact else "CRIMINAL", PALETTE.card_border_criminal),
            )
            for b_rect, lbl, b_col in labels:
                is_hov = b_rect.collidepoint(mouse_pos)
                fill = b_col if is_hov else PALETTE.text_black
                txt_col = PALETTE.text_black if is_hov else b_col
                pygame.draw.rect(self._screen, fill, b_rect, border_radius=6)
                pygame.draw.rect(self._screen, b_col, b_rect, width=1, border_radius=6)
                b_surf = btn_font.render(lbl, True, txt_col)
                self._screen.blit(b_surf, b_surf.get_rect(center=b_rect.center))

    def _render_revealed_card(
        self,
        cell: PublicCellView,
        rect: pygame.Rect,
        is_active_owner: bool,
    ) -> None:
        """Renders a picked/revealed card keeping the suspect's avatar, name, role badge, and clue."""
        assert self._screen is not None
        assert self._font_badge is not None
        assert self._font_card_prof is not None
        assert self._font_clue is not None
        assert self._font_clue_med is not None
        assert self._font_clue_small is not None
        assert self._font_clue_xs is not None

        is_innocent = cell.revealed_status == RevealedStatus.INNOCENT
        status_col = PALETTE.card_border_innocent if is_innocent else PALETTE.card_border_criminal
        badge_bg = (18, 46, 40) if is_innocent else (58, 16, 36)
        compact_card = rect.height < 125

        # Top-right status pill badge
        compact_badge = rect.width < 130
        badge_text = (
            ("INNO" if is_innocent else "CRIM")
            if compact_badge
            else ("INNOCENT" if is_innocent else "CRIMINAL")
        )
        badge_surf = self._font_badge.render(badge_text, True, status_col)
        badge_pad_x = 5 if compact_card else 6
        badge_h = 14 if compact_card else 16
        badge_w = badge_surf.get_width() + badge_pad_x * 2
        badge_rect = pygame.Rect(
            rect.right - badge_w - 7, rect.y + (4 if compact_card else 5), badge_w, badge_h
        )
        pygame.draw.rect(self._screen, badge_bg, badge_rect, border_radius=8)
        pygame.draw.rect(self._screen, status_col, badge_rect, width=1, border_radius=8)
        self._screen.blit(badge_surf, badge_surf.get_rect(center=badge_rect.center))

        # Persistent Identity Row: Avatar medallion + Name (+ Profession when tall enough)
        id_top = rect.y + (20 if compact_card else 24)
        medallion_r = 10 if compact_card else max(11, min(19, int(rect.height * 0.105)))
        row_h = medallion_r * 2 + (0 if compact_card else 2)
        medallion_cx = rect.x + 10 + medallion_r
        medallion_cy = id_top + row_h // 2

        self._draw_suspect_avatar_medallion(
            coord=cell.coord,
            center_x=medallion_cx,
            center_y=medallion_cy,
            radius=medallion_r,
            ring_color=status_col,
            bg_color=(18, 12, 28),
        )

        text_left = medallion_cx + medallion_r + (6 if compact_card else 8)
        avail_name_w = max(24, rect.right - 8 - text_left)
        spacing = 1 if rect.width < 135 else 2
        name_font = self._pick_card_name_font(
            cell.name,
            max_width=avail_name_w,
            letter_spacing=spacing,
            allow_large=rect.height >= 170,
        )

        show_prof = rect.height >= 132
        if show_prof:
            name_pos = (text_left, medallion_cy - int(name_font.get_height() * 0.62))
            self._render_spaced_text(
                cell.name,
                name_font,
                name_pos,
                fg_color=PALETTE.text_white,
                shadow_color=PALETTE.text_black,
                shadow_offset=1,
                letter_spacing=spacing,
                center=False,
            )
            prof_surf = self._font_card_prof.render(cell.profession, True, PALETTE.text_muted)
            self._screen.blit(prof_surf, (text_left, medallion_cy + 3))
        else:
            name_h = name_font.get_height()
            self._render_spaced_text(
                cell.name,
                name_font,
                (text_left, medallion_cy - name_h // 2),
                fg_color=PALETTE.text_white,
                shadow_color=PALETTE.text_black,
                shadow_offset=1,
                letter_spacing=spacing,
                center=False,
            )

        # Subtle divider between identity strip and clue body
        div_y = id_top + row_h + (3 if compact_card else 4)
        div_color = PALETTE.warm_yellow if is_active_owner else (
            (52, 108, 92) if is_innocent else (128, 48, 76)
        )
        pygame.draw.line(self._screen, div_color, (rect.x + 10, div_y), (rect.right - 10, div_y), 1)

        # Clue body: dynamically pick font size and center vertically in remaining space
        if cell.revealed_clue is not None:
            clue_top = div_y + (2 if compact_card else 4)
            clue_bottom = rect.bottom - (4 if compact_card else 6)
            clue_area_h = max(16, clue_bottom - clue_top)
            clue_max_w = max(30, rect.width - 14)

            chosen_font = self._font_clue_xs
            chosen_lines: list[str] = self._wrap_text_lines(
                cell.revealed_clue.text, chosen_font, clue_max_w
            )
            for candidate in (
                self._font_clue,
                self._font_clue_med,
                self._font_clue_small,
                self._font_clue_xs,
            ):
                lines = self._wrap_text_lines(cell.revealed_clue.text, candidate, clue_max_w)
                if len(lines) * candidate.get_linesize() <= clue_area_h:
                    chosen_font = candidate
                    chosen_lines = lines
                    break

            line_h = chosen_font.get_linesize()
            total_text_h = len(chosen_lines) * line_h
            start_y = clue_top + max(0, (clue_area_h - total_text_h) // 2) + line_h // 2

            prev_clip = self._screen.get_clip()
            self._screen.set_clip(
                pygame.Rect(rect.x + 4, clue_top, rect.width - 8, clue_area_h)
            )
            for idx, line in enumerate(chosen_lines):
                cy = start_y + idx * line_h
                sh_surf = chosen_font.render(line, True, PALETTE.text_black)
                self._screen.blit(sh_surf, sh_surf.get_rect(center=(rect.centerx + 1, cy + 1)))
                fg_surf = chosen_font.render(line, True, PALETTE.text_white)
                self._screen.blit(fg_surf, fg_surf.get_rect(center=(rect.centerx, cy)))
            self._screen.set_clip(prev_clip)

    def _render_bottom_pills(self, mouse_pos: tuple[int, int]) -> None:
        """Renders the rounded bottom pill buttons alongside their respective icons."""
        assert self._screen is not None
        assert self._font_pill is not None

        for pill in self._control_pills:
            is_auto_pill = pill.callback == self._on_auto_solve_clicked
            label = "Pause Solve" if (is_auto_pill and self._auto_solving) else pill.label
            icon = "pause" if (is_auto_pill and self._auto_solving) else pill.icon
            is_active = is_auto_pill and self._auto_solving

            is_hovered = pill.rect.collidepoint(mouse_pos)
            bg = pill.accent_color if (is_hovered or is_active) else PALETTE.pill_bg
            text_col = PALETTE.text_black if (is_hovered or is_active) else PALETTE.text_white
            shadow_col = pill.accent_color if (is_hovered or is_active) else PALETTE.text_black

            pygame.draw.rect(self._screen, bg, pill.rect, border_radius=19)
            if not (is_hovered or is_active):
                pygame.draw.rect(
                    self._screen, pill.accent_color, pill.rect, width=2, border_radius=19
                )

            if icon:
                est_text_w = self._font_pill.size(label)[0] + len(label) * 1
                text_cx = pill.rect.centerx + 11
                icon_cx = max(pill.rect.x + 18, text_cx - (est_text_w // 2) - 16)
                self._draw_icon(icon, icon_cx, pill.rect.centery, text_col)
            else:
                text_cx = pill.rect.centerx

            self._render_spaced_text(
                label,
                self._font_pill,
                (text_cx, pill.rect.centery),
                fg_color=text_col,
                shadow_color=shadow_col,
                shadow_offset=1,
                letter_spacing=1,
                center=True,
            )

    def _render_wrapped_text(
        self,
        text: str,
        font: pygame.font.Font,
        color: tuple[int, int, int],
        x: int,
        y: int,
        max_width: int,
        center_horizontal: bool = False,
        card_centerx: int = 0,
        shadow: bool = False,
    ) -> None:
        """Word-wraps and renders multi-line text with optional centering and drop shadow."""
        assert self._screen is not None
        lines = self._wrap_text_lines(text, font, max_width)
        line_height = font.get_linesize()
        for i, line in enumerate(lines):
            line_y = y + i * line_height
            if shadow:
                sh_surf = font.render(line, True, PALETTE.text_black)
                if center_horizontal:
                    self._screen.blit(
                        sh_surf, sh_surf.get_rect(center=(card_centerx + 1, line_y + 1))
                    )
                else:
                    self._screen.blit(sh_surf, (x + 1, line_y + 1))

            surf = font.render(line, True, color)
            if center_horizontal:
                self._screen.blit(surf, surf.get_rect(center=(card_centerx, line_y)))
            else:
                self._screen.blit(surf, (x, line_y))

    def _build_settings_buttons(self) -> None:
        """Builds centered Settings modal buttons for the current window size."""
        modal_w, modal_h = 320, 220
        start_x = (self._win_w - modal_w) // 2
        start_y = (self._win_h - modal_h) // 2

        mode_label = "Windowed Mode" if self._is_windowed_fullscreen else "Fullscreen Mode"
        self._settings_menu_btns = [
            UIButton(
                mode_label,
                pygame.Rect(start_x + 40, start_y + 80, 240, 40),
                self._toggle_and_close_settings,
                PALETTE.warm_yellow,
            ),
            UIButton(
                "Quit Game",
                pygame.Rect(start_x + 40, start_y + 140, 240, 40),
                self._quit_game,
                PALETTE.coral_pink,
            ),
        ]

    def _on_settings_clicked(self) -> None:
        """Toggles the Settings overlay in the center of the screen."""
        self._show_settings = not self._show_settings
        if self._show_settings:
            self._build_settings_buttons()

    def _toggle_and_close_settings(self) -> None:
        self.toggle_windowed_fullscreen()
        self._show_settings = False

    def _render_settings_overlay(self, mouse_pos: tuple[int, int]) -> None:
        """Draws a darkened background and the Settings modal."""
        assert self._screen is not None
        assert self._font_section is not None
        assert self._font_coord is not None

        overlay = pygame.Surface((self._win_w, self._win_h), pygame.SRCALPHA)
        overlay.fill((14, 10, 22, 180))
        self._screen.blit(overlay, (0, 0))

        modal_w, modal_h = 320, 220
        modal_rect = pygame.Rect(
            (self._win_w - modal_w) // 2, (self._win_h - modal_h) // 2, modal_w, modal_h
        )
        pygame.draw.rect(self._screen, PALETTE.pill_bg, modal_rect, border_radius=16)
        pygame.draw.rect(self._screen, PALETTE.text_muted, modal_rect, width=2, border_radius=16)

        self._render_spaced_text(
            "MENU",
            self._font_section,
            (modal_rect.centerx, modal_rect.y + 35),
            fg_color=PALETTE.text_white,
            center=True,
        )

        for btn in self._settings_menu_btns:
            is_hovered = btn.rect.collidepoint(mouse_pos)
            bg = btn.accent_color if is_hovered else PALETTE.card_unknown_bg
            txt_col = PALETTE.text_black if is_hovered else PALETTE.text_white
            pygame.draw.rect(self._screen, bg, btn.rect, border_radius=8)
            if not is_hovered:
                pygame.draw.rect(self._screen, btn.accent_color, btn.rect, width=1, border_radius=8)
            btn_surf = self._font_coord.render(btn.label, True, txt_col)
            self._screen.blit(btn_surf, btn_surf.get_rect(center=btn.rect.center))

    def _render_level_select_overlay(self, mouse_pos: tuple[int, int]) -> None:
        """Renders a data-driven level selection modal over the game."""
        assert self._screen is not None
        assert self._font_logo_compact is not None
        assert self._font_coord is not None

        overlay = pygame.Surface((self._win_w, self._win_h), pygame.SRCALPHA)
        overlay.fill((14, 10, 22, 210))
        self._screen.blit(overlay, (0, 0))

        modal_rect = self._get_level_modal_rect()
        pygame.draw.rect(self._screen, PALETTE.pill_bg, modal_rect, border_radius=16)
        pygame.draw.rect(self._screen, PALETTE.coral_pink, modal_rect, width=2, border_radius=16)

        self._render_spaced_text(
            "SELECT PUZZLE",
            self._font_logo_compact,
            (modal_rect.centerx, modal_rect.y + 46),
            fg_color=PALETTE.text_white,
            shadow_color=PALETTE.magenta,
            center=True,
        )

        for btn in self._level_buttons:
            is_hovered = btn.rect.collidepoint(mouse_pos)
            bg = btn.accent_color if is_hovered else PALETTE.card_unknown_bg
            txt_col = PALETTE.text_black if is_hovered else PALETTE.text_white

            pygame.draw.rect(self._screen, bg, btn.rect, border_radius=8)
            if not is_hovered:
                pygame.draw.rect(self._screen, btn.accent_color, btn.rect, width=1, border_radius=8)

            btn_surf = self._font_coord.render(btn.label, True, txt_col)
            self._screen.blit(btn_surf, btn_surf.get_rect(center=btn.rect.center))
