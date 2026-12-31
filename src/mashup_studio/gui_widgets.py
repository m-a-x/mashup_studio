"""Bespoke HiDPI custom-painted PySide6 studio instruments and UX overlays.

Implements premier audio-engineering UI components under Licensing Track B
(``PySide6`` LGPLv3 + stdlib + internal ``mashup_studio`` modules only):

- :class:`BipolarDbSlider`: center-detent unity (0.0 dB) studio fader with directional
  glow fill, graduated scale ticks, kill-state visual feedback, Shift fine precision,
  and double-click reset to unity.
- :class:`IsolatorCurveWidget`: live FabFilter-inspired logarithmic 20 Hz-20 kHz
  frequency-response graph visualizing the 100 Hz 24 dB/oct vocal HPF, 3-band
  full-kill DJ isolator (246 Hz / 2.5 kHz), and vocal pocket carve dip.
- :class:`CamelotWheelWidget`: interactive 24-key concentric Camelot harmonic wheel
  showing Master Key, Compatible Mixing Zone, Source/Applied keys, transposition
  vector arcs (including Split-Transposition dual arcs), and direct click-to-transpose
  / Shift+click-to-set-master interaction.
- :class:`TimelineMinimapBar`: bird's-eye interactive horizontal overview scrubber and
  zoom lens displaying phrases, stem clips, cues, loop region, and playhead.
- :class:`StereoLevelMeterWidget`: studio L/R segmented peak-hold LED meter with dBFS
  scale markers and peak-clip indicator.
- :class:`CamelotBadgeDelegate`: custom ``QStyledItemDelegate`` rendering color-coded
  Camelot key pills in the virtualized 5,000+ track library browser.
- :class:`StudioCommandPaletteDialog`: keyboard-first ``Ctrl+K`` fuzzy command palette
  with category pills, shortcut keycaps, and dynamic phrase/cue jump actions.
- :class:`StudioComboBox`: studio-grade ``QComboBox`` with guaranteed cross-platform
  (Wayland/X11/Windows/macOS) popup collapse on selection, auto-expanding popup width,
  accidental wheel-scroll protection, and custom antialiased vector chevron indicator.
- :class:`StudioToastOverlay`: sleek non-blocking floating toast with optional quick
  action button (e.g. one-click Undo).
- :class:`TapTempoTracker`: outlier-resistant DJ tap-tempo BPM estimator.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from PySide6 import QtCore, QtGui, QtWidgets

from mashup_studio.contracts import (
    MAX_BPM,
    MAX_GAIN_DB,
    MIN_BPM,
    MIN_GAIN_DB,
    CamelotKey,
    CamelotRing,
    ContractValidationError,
    IsolatorSettings,
    MashupProjectManifest,
)
from mashup_studio.timeline_state import (
    PHRASE_COLORS_RGBA,
    STEM_BADGE_COLORS_RGBA,
    ClipTimeMap,
    master_beat_to_timeline_frame,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mashup_studio.gui_models import HarmonicMatchBadgeState


# ---------------------------------------------------------------------------
# Camelot Harmonic Wheel Color Palette (12-sector perceptually balanced hues)
# ---------------------------------------------------------------------------

CAMELOT_SECTOR_HEX: Final[dict[int, str]] = {
    1: "#2DD4BF",  # Teal
    2: "#34D399",  # Emerald
    3: "#4ADE80",  # Green
    4: "#A3E635",  # Lime
    5: "#FACC15",  # Yellow
    6: "#FB923C",  # Orange
    7: "#F87171",  # Coral Red
    8: "#F472B6",  # Rose Pink
    9: "#E879F9",  # Fuchsia
    10: "#C084FC",  # Purple
    11: "#818CF8",  # Indigo
    12: "#38BDF8",  # Electric Cyan
}


def camelot_sector_color(number: int) -> QtGui.QColor:
    """Return the studio accent color for Camelot clock sector ``number`` (1..12)."""
    slot = ((int(number) - 1) % 12) + 1
    return QtGui.QColor(CAMELOT_SECTOR_HEX[slot])


def _rgba_tuple_to_qcolor(
    rgba: tuple[float, float, float, float], alpha_mul: float = 1.0
) -> QtGui.QColor:
    r = max(0, min(255, round(rgba[0] * 255.0)))
    g = max(0, min(255, round(rgba[1] * 255.0)))
    b = max(0, min(255, round(rgba[2] * 255.0)))
    a = max(0, min(255, round(rgba[3] * alpha_mul * 255.0)))
    return QtGui.QColor(r, g, b, a)


# ---------------------------------------------------------------------------
# 1. Tap Tempo Estimator (`TapTempoTracker`)
# ---------------------------------------------------------------------------


class TapTempoTracker:
    """Outlier-resistant DJ tap-tempo estimator with automatic inactivity reset."""

    def __init__(self, *, timeout_s: float = 2.2, max_taps: int = 8) -> None:
        self._timeout_s = max(0.5, float(timeout_s))
        self._max_taps = max(2, int(max_taps))
        self._taps: list[float] = []

    @property
    def tap_count(self) -> int:
        return len(self._taps)

    def reset(self) -> None:
        self._taps.clear()

    def tap(self, now_s: float | None = None) -> float | None:
        """Record a tap timestamp and return estimated BPM (or ``None`` on first tap)."""
        ts = time.monotonic() if now_s is None else float(now_s)
        if not math.isfinite(ts):
            return None
        if self._taps and (ts - self._taps[-1]) > self._timeout_s:
            self._taps.clear()
        if self._taps and ts <= self._taps[-1]:
            return None
        self._taps.append(ts)
        if len(self._taps) > self._max_taps:
            del self._taps[0]
        if len(self._taps) < 2:
            return None

        intervals = [
            self._taps[i] - self._taps[i - 1]
            for i in range(1, len(self._taps))
            if self._taps[i] > self._taps[i - 1]
        ]
        if not intervals:
            return None

        # Reject wild single outliers when >= 4 intervals are available
        if len(intervals) >= 4:
            sorted_iv = sorted(intervals)
            med = sorted_iv[len(sorted_iv) // 2]
            filtered = [dt for dt in intervals if 0.65 * med <= dt <= 1.35 * med]
            if filtered:
                intervals = filtered

        mean_dt = sum(intervals) / float(len(intervals))
        if mean_dt <= 1e-4:
            return None
        bpm = 60.0 / mean_dt
        return round(max(MIN_BPM, min(MAX_BPM, bpm)), 1)


# ---------------------------------------------------------------------------
# 2. Tactile Center-Detent Bipolar Studio Slider (`BipolarDbSlider`)
# ---------------------------------------------------------------------------


class BipolarDbSlider(QtWidgets.QSlider):
    """Custom-painted studio dB fader with center-zero fill, detent notch, & double-click reset."""

    reset_requested = QtCore.Signal()

    def __init__(
        self,
        orientation: QtCore.Qt.Orientation = QtCore.Qt.Orientation.Horizontal,
        parent: QtWidgets.QWidget | None = None,
        *,
        default_value: int = 0,
        accent_color: str = "#38BDF8",
        bipolar: bool = True,
    ) -> None:
        super().__init__(orientation, parent)
        self._default_value = int(default_value)
        self._accent = QtGui.QColor(accent_color)
        self._bipolar = bool(bipolar)
        self._killed = False
        self._hovered = False
        self._fine_anchor_x: float | None = None
        self._fine_anchor_val: int = 0
        self._drag_start_val: int = int(default_value)
        self.setMouseTracking(True)
        self.setMinimumHeight(20)
        self.setMaximumHeight(22)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

    @property
    def is_killed(self) -> bool:
        return self._killed

    def set_killed(self, killed: bool) -> None:
        flag = bool(killed)
        if self._killed != flag:
            self._killed = flag
            self.update()

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def cancel_fine_drag(self, *, emit_released: bool = False) -> None:
        """Clear any in-progress pointer or Shift fine-drag state cleanly."""
        was_down = self.isSliderDown()
        was_fine = self._fine_anchor_x is not None
        self._fine_anchor_x = None
        if was_down:
            if not was_fine:
                center = QtCore.QPointF(self.rect().center())
                rel = QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonRelease,
                    center,
                    center,
                    QtCore.Qt.MouseButton.LeftButton,
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                )
                if emit_released:
                    super().mouseReleaseEvent(rel)
                else:
                    with QtCore.QSignalBlocker(self):
                        super().mouseReleaseEvent(rel)
            if self.isSliderDown():
                if emit_released:
                    self.setSliderDown(False)
                else:
                    with QtCore.QSignalBlocker(self):
                        self.setSliderDown(False)
            self.update()

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:
        if self._fine_anchor_x is not None or self.isSliderDown():
            self.cancel_fine_drag(emit_released=True)
        super().focusOutEvent(event)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        if (
            event.type() == QtCore.QEvent.Type.EnabledChange
            and not self.isEnabled()
            and (self._fine_anchor_x is not None or self.isSliderDown())
        ):
            self.cancel_fine_drag(emit_released=True)
        super().changeEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key.Key_Escape and (
            self._fine_anchor_x is not None or self.isSliderDown()
        ):
            if self.value() != self._drag_start_val:
                self.setValue(self._drag_start_val)
            self.cancel_fine_drag(emit_released=True)
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._fine_anchor_x is not None and self.isSliderDown():
            # Ignore secondary mouse buttons during an active Shift fine-drag so
            # _fine_anchor_x is never cleared before LeftButton release.
            event.accept()
            return
        if (
            self.isEnabled()
            and event.button() == QtCore.Qt.MouseButton.LeftButton
            and (event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        ):
            self.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
            self._fine_anchor_x = float(event.position().x())
            self._fine_anchor_val = int(self.value())
            self._drag_start_val = self._fine_anchor_val
            self.setSliderDown(True)
            event.accept()
            return
        self._fine_anchor_x = None
        if self.isEnabled() and not self.isSliderDown():
            self._drag_start_val = int(self.value())
            self._fine_anchor_val = self._drag_start_val
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._fine_anchor_x is not None and self.isSliderDown():
            if not self.isEnabled():
                self.cancel_fine_drag(emit_released=True)
                event.accept()
                return
            dx = float(event.position().x()) - self._fine_anchor_x
            # 2 px = 0.1 dB fine precision (0.05 dB/px; 1 slider unit = 0.1 dB)
            target = round(self._fine_anchor_val + dx * 0.5)
            clamped = max(self.minimum(), min(self.maximum(), target))
            if clamped != self.value():
                self.setValue(clamped)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._fine_anchor_x is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._fine_anchor_x = None
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if self.isEnabled() and event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self.value() != self._default_value:
                self.setValue(self._default_value)
            self.reset_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _value_to_x(self, val: float, track_left: float, track_width: float) -> float:
        lo = float(self.minimum())
        hi = float(self.maximum())
        span = max(1.0, hi - lo)
        frac = max(0.0, min(1.0, (val - lo) / span))
        return track_left + frac * track_width

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect = QtCore.QRectF(self.rect())
        thumb_r = 6.5
        track_left = rect.left() + thumb_r + 2.0
        track_right = rect.right() - thumb_r - 2.0
        track_w = max(4.0, track_right - track_left)
        cy = rect.center().y()
        track_h = 5.0

        enabled = self.isEnabled()
        killed = self._killed

        # 1. Recessed groove
        groove_rect = QtCore.QRectF(track_left, cy - track_h * 0.5, track_w, track_h)
        groove_bg = QtGui.QColor("#141926" if enabled else "#10131C")
        groove_border = QtGui.QColor("#26314A" if enabled else "#1B2232")
        painter.setPen(QtGui.QPen(groove_border, 1.0))
        painter.setBrush(groove_bg)
        painter.drawRoundedRect(groove_rect, 2.5, 2.5)

        # 2. Unity (default_value) detent tick mark
        zero_x = self._value_to_x(float(self._default_value), track_left, track_w)
        if enabled:
            tick_col = QtGui.QColor("#475569" if not killed else "#6B2737")
            painter.setPen(QtGui.QPen(tick_col, 1.2))
            painter.drawLine(
                QtCore.QPointF(zero_x, cy - track_h * 0.5 - 3.0),
                QtCore.QPointF(zero_x, cy - track_h * 0.5 - 0.5),
            )
            painter.drawLine(
                QtCore.QPointF(zero_x, cy + track_h * 0.5 + 0.5),
                QtCore.QPointF(zero_x, cy + track_h * 0.5 + 3.0),
            )

        # 3. Directional luminous fill (from unity 0 dB toward thumb, or left-to-thumb if unipolar)
        val_x = self._value_to_x(float(self.value()), track_left, track_w)
        anchor_x = zero_x if self._bipolar else track_left
        fill_x0 = min(anchor_x, val_x)
        fill_x1 = max(anchor_x, val_x)

        if enabled and (fill_x1 - fill_x0) >= 1.0:
            fill_col = QtGui.QColor(self._accent)
            if killed:
                fill_col = QtGui.QColor("#7F1D1D")
                fill_col.setAlpha(155)
            elif self._bipolar and self.value() < self._default_value:
                # Attenuation uses slightly softer saturation than boost so polarity is unmistakable
                fill_col.setAlpha(175)
            else:
                fill_col.setAlpha(240)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(fill_col)
            painter.drawRoundedRect(
                QtCore.QRectF(fill_x0, cy - track_h * 0.5 + 0.5, fill_x1 - fill_x0, track_h - 1.0),
                2.0,
                2.0,
            )

        # 4. Subtle glow halo behind thumb on hover / active
        if enabled and (self._hovered or self.isSliderDown()):
            halo_col = QtGui.QColor("#EF4444" if killed else self._accent)
            halo_col.setAlpha(65 if self.isSliderDown() else 42)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(halo_col)
            painter.drawEllipse(QtCore.QPointF(val_x, cy), thumb_r + 3.5, thumb_r + 3.5)

        # 5. Precision metallic-feel studio thumb
        if not enabled:
            thumb_fill = QtGui.QColor("#334155")
            thumb_ring = QtGui.QColor("#475569")
        elif killed:
            thumb_fill = QtGui.QColor("#451A22")
            thumb_ring = QtGui.QColor("#F87171")
        else:
            at_unity = self.value() == self._default_value
            thumb_fill = QtGui.QColor(
                "#F8FAFC" if (self._hovered or self.isSliderDown()) else "#E2E8F0"
            )
            thumb_ring = QtGui.QColor(self._accent)
            if at_unity and not self._hovered:
                thumb_ring = thumb_ring.lighter(115)

        painter.setPen(QtGui.QPen(thumb_ring, 2.0))
        painter.setBrush(thumb_fill)
        painter.drawEllipse(QtCore.QPointF(val_x, cy), thumb_r - 0.5, thumb_r - 0.5)

        # Center dot inside thumb when locked cleanly at unity
        if enabled and not killed and self.value() == self._default_value:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(self._accent)
            painter.drawEllipse(QtCore.QPointF(val_x, cy), 1.8, 1.8)

        painter.end()


# ---------------------------------------------------------------------------
# 3. Live 3-Band Isolator + HPF + Vocal Pocket EQ Response Graph
# ---------------------------------------------------------------------------


class IsolatorCurveWidget(QtWidgets.QWidget):
    """FabFilter-inspired interactive logarithmic 20 Hz-20 kHz EQ curve & band node controller.

    - Drag the Low (crimson), Mid (emerald), or High (cyan) frequency handles vertically to
      sculpt band gain directly on the response curve (hold Shift for fine precision).
    - Double-click any handle to reset that band to 0.0 dB; right-click a handle to toggle
      Full-Kill; double-click empty graph space to reset the entire 3-band EQ.
    """

    reset_requested = QtCore.Signal()
    band_drag_started = QtCore.Signal(str)  # "low" | "mid" | "high"
    band_gain_changed = QtCore.Signal(str, float, bool)  # (band, gain_db, commit)
    band_drag_finished = QtCore.Signal()
    band_drag_cancelled = QtCore.Signal()
    band_kill_toggled = QtCore.Signal(str)  # "low" | "mid" | "high"

    _MIN_HZ: Final[float] = 20.0
    _MAX_HZ: Final[float] = 20_000.0
    _MIN_DB: Final[float] = -32.0
    _MAX_DB: Final[float] = 14.0
    _NODE_HIT_RADIUS_PX: Final[float] = 12.0

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._isolator: IsolatorSettings = IsolatorSettings()
        self._enabled_clip: bool = False
        self._hovered_band: str | None = None
        self._drag_band: str | None = None
        self._drag_start_y: float = 0.0
        self._drag_start_db: float = 0.0
        self._drag_start_killed: bool = False
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(164, 118)
        self.setMaximumWidth(236)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setToolTip(
            "Interactive 3-Band Isolator EQ Curve: Drag L/M/H nodes vertically to sculpt gain "
            "(Shift = fine) · Right-click node = Kill · Double-click node/graph = Reset"
        )

    @property
    def isolator(self) -> IsolatorSettings:
        return self._isolator

    @property
    def hovered_band(self) -> str | None:
        return self._hovered_band

    @property
    def active_drag_band(self) -> str | None:
        return self._drag_band

    def cancel_active_drag(self, *, emit_finished: bool = False) -> None:
        """Clear any in-progress EQ node drag state cleanly."""
        if self._drag_band is None:
            return
        self._drag_band = None
        self._drag_start_killed = False
        self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        if emit_finished:
            self.band_drag_finished.emit()
        self.update()

    def set_isolator(self, isolator: IsolatorSettings, *, has_clip: bool = True) -> None:
        changed = self._isolator != isolator or self._enabled_clip != bool(has_clip)
        if changed:
            self._isolator = isolator
            self._enabled_clip = bool(has_clip)
        if not self._enabled_clip and self._drag_band is not None:
            self.cancel_active_drag(emit_finished=True)
        elif changed:
            self.update()

    def _plot_rect(self) -> QtCore.QRectF:
        outer = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        return outer.adjusted(6.0, 15.0, -6.0, -15.0)

    def _hz_to_x(self, hz: float, plot: QtCore.QRectF) -> float:
        log_min = math.log10(self._MIN_HZ)
        log_max = math.log10(self._MAX_HZ)
        t = (math.log10(max(self._MIN_HZ, min(self._MAX_HZ, hz))) - log_min) / (log_max - log_min)
        return plot.left() + t * plot.width()

    def _db_to_y(self, db: float, plot: QtCore.QRectF) -> float:
        t = (db - self._MIN_DB) / (self._MAX_DB - self._MIN_DB)
        return plot.bottom() - max(0.0, min(1.0, t)) * plot.height()

    def _band_node_specs(
        self, plot: QtCore.QRectF
    ) -> tuple[tuple[str, str, float, float, bool, str, QtCore.QPointF], ...]:
        """Return ``(band_id, short_lbl, freq_hz, gain_db, killed, hex_col, center_pt)``."""
        iso = self._isolator
        f_lo = max(45.0, min(iso.low_crossover_hz * 0.42, 140.0))
        f_mid = math.sqrt(max(60.0, iso.low_crossover_hz) * max(400.0, iso.high_crossover_hz))
        f_hi = min(14_000.0, max(iso.high_crossover_hz * 2.6, 5_500.0))
        specs = (
            ("low", "L", f_lo, iso.low_gain_db, iso.low_kill, "#F87171"),
            ("mid", "M", f_mid, iso.mid_gain_db, iso.mid_kill, "#4ADE80"),
            ("high", "H", f_hi, iso.high_gain_db, iso.high_kill, "#38BDF8"),
        )
        out: list[tuple[str, str, float, float, bool, str, QtCore.QPointF]] = []
        for band_id, short_lbl, hz, gain_db, killed, hex_col in specs:
            vis_db = self._MIN_DB + 2.0 if killed else max(self._MIN_DB, min(self._MAX_DB, gain_db))
            pt = QtCore.QPointF(self._hz_to_x(hz, plot), self._db_to_y(vis_db, plot))
            out.append((band_id, short_lbl, hz, gain_db, killed, hex_col, pt))
        return tuple(out)

    def hit_test_band_node(self, pos: QtCore.QPointF) -> str | None:
        if not self._enabled_clip:
            return None
        plot = self._plot_rect()
        if plot.width() < 24.0 or plot.height() < 24.0:
            return None
        best_band: str | None = None
        best_dist = self._NODE_HIT_RADIUS_PX
        for band_id, _lbl, _hz, _db, _kill, _col, pt in self._band_node_specs(plot):
            dist = math.hypot(pos.x() - pt.x(), pos.y() - pt.y())
            if dist <= best_dist:
                best_dist = dist
                best_band = band_id
        return best_band

    def _band_gain_value(self, band_id: str) -> float:
        if band_id == "low":
            return float(self._isolator.low_gain_db)
        if band_id == "mid":
            return float(self._isolator.mid_gain_db)
        return float(self._isolator.high_gain_db)

    def _band_kill_value(self, band_id: str) -> bool:
        if band_id == "low":
            return bool(self._isolator.low_kill)
        if band_id == "mid":
            return bool(self._isolator.mid_kill)
        return bool(self._isolator.high_kill)

    def _cancel_drag(self, *, restore_initial: bool = True) -> None:
        if self._drag_band is None:
            return
        band = self._drag_band
        initial_db = self._drag_start_db
        initial_killed = self._drag_start_killed
        self._drag_band = None
        self._drag_start_killed = False
        self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        if restore_initial and self._enabled_clip:
            self.band_gain_changed.emit(band, initial_db, False)
            if self._band_kill_value(band) != initial_killed:
                self.band_kill_toggled.emit(band)
            if (
                self._band_gain_value(band) != initial_db
                or self._band_kill_value(band) != initial_killed
            ):
                if band == "low":
                    self._isolator = replace(
                        self._isolator,
                        low_gain_db=initial_db,
                        low_kill=initial_killed,
                    )
                elif band == "mid":
                    self._isolator = replace(
                        self._isolator,
                        mid_gain_db=initial_db,
                        mid_kill=initial_killed,
                    )
                else:
                    self._isolator = replace(
                        self._isolator,
                        high_gain_db=initial_db,
                        high_kill=initial_killed,
                    )
            self.band_drag_cancelled.emit()
        else:
            self.band_drag_finished.emit()
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_band is not None:
            event.accept()
            return
        if not self._enabled_clip or not self.isEnabled():
            super().mousePressEvent(event)
            return
        hit = self.hit_test_band_node(event.position())
        if event.button() == QtCore.Qt.MouseButton.RightButton and hit is not None:
            self.band_kill_toggled.emit(hit)
            event.accept()
            return
        if event.button() == QtCore.Qt.MouseButton.LeftButton and hit is not None:
            self.setFocus(QtCore.Qt.FocusReason.MouseFocusReason)
            self._drag_band = hit
            self._hovered_band = hit
            self._drag_start_y = float(event.position().y())
            self._drag_start_db = self._band_gain_value(hit)
            self._drag_start_killed = self._band_kill_value(hit)
            self.setCursor(QtCore.Qt.CursorShape.SizeVerCursor)
            self.band_drag_started.emit(hit)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self._enabled_clip or not self.isEnabled():
            if self._drag_band is not None:
                self.cancel_active_drag(emit_finished=True)
            super().mouseMoveEvent(event)
            return
        if self._drag_band is not None:
            plot = self._plot_rect()
            dy = self._drag_start_y - float(event.position().y())
            db_per_px = (self._MAX_DB - self._MIN_DB) / max(32.0, plot.height())
            scale = 0.25 if (event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier) else 1.0
            raw_db = self._drag_start_db + dy * db_per_px * scale
            clamped_db = round(max(MIN_GAIN_DB, min(MAX_GAIN_DB, raw_db)), 1)
            if abs(clamped_db) < 0.35 and not (
                event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier
            ):
                clamped_db = 0.0
            self.band_gain_changed.emit(self._drag_band, clamped_db, False)
            self.update()
            event.accept()
            return

        hit = self.hit_test_band_node(event.position())
        if hit != self._hovered_band:
            self._hovered_band = hit
            self.setCursor(
                QtCore.Qt.CursorShape.SizeVerCursor
                if hit is not None
                else QtCore.Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_band is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_band = None
            self._drag_start_killed = False
            hit = self.hit_test_band_node(event.position())
            self._hovered_band = hit
            self.setCursor(
                QtCore.Qt.CursorShape.SizeVerCursor
                if hit is not None
                else QtCore.Qt.CursorShape.ArrowCursor
            )
            self.band_drag_finished.emit()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        if self._drag_band is None and self._hovered_band is not None:
            self._hovered_band = None
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:
        if self._drag_band is not None:
            self._cancel_drag(restore_initial=False)
        super().focusOutEvent(event)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        if (
            event.type() == QtCore.QEvent.Type.EnabledChange
            and not self.isEnabled()
            and self._drag_band is not None
        ):
            self.cancel_active_drag(emit_finished=True)
        super().changeEvent(event)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        if self._drag_band is not None:
            self.cancel_active_drag(emit_finished=True)
        super().hideEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key.Key_Escape and self._drag_band is not None:
            self._cancel_drag(restore_initial=True)
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._enabled_clip and event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self._drag_band is not None:
                self.cancel_active_drag(emit_finished=True)
            hit = self.hit_test_band_node(event.position())
            if hit is not None:
                self.band_gain_changed.emit(hit, 0.0, True)
            else:
                self.reset_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    @classmethod
    def evaluate_response_db(cls, freq_hz: float, iso: IsolatorSettings) -> float:
        """Compute approximate combined magnitude response in dB at ``freq_hz``."""
        f = max(10.0, float(freq_hz))
        f_lo = max(40.0, float(iso.low_crossover_hz))
        f_hi = max(f_lo * 1.5, float(iso.high_crossover_hz))

        # 4th-order Linkwitz-Riley-style power crossover weights (sum to 1.0)
        r_lo4 = (f / f_lo) ** 4
        w_low = 1.0 / (1.0 + r_lo4)
        w_above_lo = r_lo4 / (1.0 + r_lo4)

        r_hi4 = (f / f_hi) ** 4
        w_mid = w_above_lo / (1.0 + r_hi4)
        w_high = w_above_lo * (r_hi4 / (1.0 + r_hi4))

        g_low = 0.0 if iso.low_kill else (10.0 ** (iso.low_gain_db / 20.0))
        g_mid = 0.0 if iso.mid_kill else (10.0 ** (iso.mid_gain_db / 20.0))
        g_high = 0.0 if iso.high_kill else (10.0 ** (iso.high_gain_db / 20.0))

        lin_mag = w_low * g_low + w_mid * g_mid + w_high * g_high

        # 24 dB/oct Butterworth Vocal HPF
        if iso.high_pass_enabled:
            fc = max(20.0, float(iso.high_pass_hz))
            hpf_mag = 1.0 / math.sqrt(1.0 + (fc / f) ** 8)
            lin_mag *= hpf_mag

        db = -60.0 if lin_mag <= 1e-4 else (20.0 * math.log10(lin_mag))

        # Dual vocal pocket carve bells (~320 Hz warmth & ~1.8 kHz presence)
        if iso.vocal_pocket_carve_db < -0.05:
            carve = float(iso.vocal_pocket_carve_db)
            d1 = math.log2(f / 320.0) / 0.55
            d2 = math.log2(f / 1850.0) / 0.72
            bell = math.exp(-0.5 * d1 * d1) * 0.72 + math.exp(-0.5 * d2 * d2) * 1.0
            db += carve * min(1.0, bell)

        return max(cls._MIN_DB, min(cls._MAX_DB, db))

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        outer = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        border_col = QtGui.QColor("#38BDF8" if self._drag_band is not None else "#232C40")
        painter.setPen(QtGui.QPen(border_col, 1.0))
        painter.setBrush(QtGui.QColor("#0B0E16"))
        painter.drawRoundedRect(outer, 7.0, 7.0)

        plot = self._plot_rect()
        if plot.width() < 24.0 or plot.height() < 24.0:
            painter.end()
            return

        log_min = math.log10(self._MIN_HZ)
        log_max = math.log10(self._MAX_HZ)

        iso = self._isolator
        x_lo_xover = self._hz_to_x(iso.low_crossover_hz, plot)
        x_hi_xover = self._hz_to_x(iso.high_crossover_hz, plot)
        y_zero = self._db_to_y(0.0, plot)

        # Subtle RGB band zone backdrops matching waveform frequencies
        band_zones = (
            (plot.left(), x_lo_xover, QtGui.QColor(239, 68, 68, 18 if not iso.low_kill else 6)),
            (x_lo_xover, x_hi_xover, QtGui.QColor(34, 197, 94, 15 if not iso.mid_kill else 6)),
            (
                x_hi_xover,
                plot.right(),
                QtGui.QColor(56, 189, 248, 18 if not iso.high_kill else 6),
            ),
        )
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        for bx0, bx1, bcol in band_zones:
            painter.setBrush(bcol)
            painter.drawRect(QtCore.QRectF(bx0, plot.top(), max(0.0, bx1 - bx0), plot.height()))

        # Subtle frequency grid lines & evenly spaced log-axis captions (zero crowding)
        font = QtGui.QFont("JetBrains Mono", 7)
        painter.setFont(font)
        grid_lines = (100.0, iso.low_crossover_hz, 1000.0, iso.high_crossover_hz, 10000.0)
        for hz in grid_lines:
            gx = self._hz_to_x(hz, plot)
            is_xover = math.isclose(hz, iso.low_crossover_hz, abs_tol=1e-6) or math.isclose(
                hz, iso.high_crossover_hz, abs_tol=1e-6
            )
            pen = QtGui.QPen(
                QtGui.QColor("#2A364F" if is_xover else "#192030"),
                1.0,
                QtCore.Qt.PenStyle.DashLine if is_xover else QtCore.Qt.PenStyle.SolidLine,
            )
            painter.setPen(pen)
            painter.drawLine(QtCore.QPointF(gx, plot.top()), QtCore.QPointF(gx, plot.bottom()))

        painter.setPen(QtGui.QColor("#64748B"))
        for hz, label in ((100.0, "100"), (500.0, "500"), (2500.0, "2.5k"), (10000.0, "10k")):
            gx = self._hz_to_x(hz, plot)
            painter.drawText(
                QtCore.QRectF(gx - 15.0, plot.bottom() + 1.0, 30.0, 12.0),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                label,
            )

        # Header caption (shows live hovered/dragged band telemetry in FabFilter Pro-Q style!)
        focus_band = self._drag_band or self._hovered_band
        if self._enabled_clip and focus_band is not None:
            b_kill = (
                iso.low_kill
                if focus_band == "low"
                else (iso.mid_kill if focus_band == "mid" else iso.high_kill)
            )
            b_val = self._band_gain_value(focus_band)
            hdr_txt = (
                f"{focus_band.upper()} KILL" if b_kill else f"{focus_band.upper()} {b_val:+.1f} dB"
            )
            hdr_col = (
                "#F87171"
                if (b_kill or focus_band == "low")
                else ("#4ADE80" if focus_band == "mid" else "#38BDF8")
            )
        else:
            hdr_txt = "INTERACTIVE EQ" if self._enabled_clip else "EQ CURVE (IDLE)"
            hdr_col = "#7DD3FC" if self._enabled_clip else "#475569"
        painter.setPen(QtGui.QColor(hdr_col))
        painter.drawText(
            QtCore.QRectF(outer.left() + 7.0, outer.top() + 2.0, outer.width() - 14.0, 12.0),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            hdr_txt,
        )

        # 0 dB horizontal reference axis
        painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1.0, QtCore.Qt.PenStyle.DotLine))
        painter.drawLine(QtCore.QPointF(plot.left(), y_zero), QtCore.QPointF(plot.right(), y_zero))

        # Sample frequency response curve
        n_pts = 84
        curve_path = QtGui.QPainterPath()
        fill_path = QtGui.QPainterPath()
        for i in range(n_pts):
            t = float(i) / float(n_pts - 1)
            hz = 10.0 ** (log_min + t * (log_max - log_min))
            db = self.evaluate_response_db(hz, iso) if self._enabled_clip else 0.0
            px = plot.left() + t * plot.width()
            py = self._db_to_y(db, plot)
            if i == 0:
                curve_path.moveTo(px, py)
                fill_path.moveTo(px, y_zero)
                fill_path.lineTo(px, py)
            else:
                curve_path.lineTo(px, py)
                fill_path.lineTo(px, py)
        fill_path.lineTo(plot.right(), y_zero)
        fill_path.closeSubpath()

        # Horizontal spectral gradient along the curve (Crimson -> Emerald -> Cyan)
        grad = QtGui.QLinearGradient(plot.left(), 0.0, plot.right(), 0.0)
        plot_w = max(1.0, plot.width())
        lo_stop = max(0.05, min(0.45, (x_lo_xover - plot.left()) / plot_w))
        hi_stop = max(lo_stop + 0.1, min(0.95, (x_hi_xover - plot.left()) / plot_w))

        if self._enabled_clip:
            c_lo = QtGui.QColor("#7F1D1D" if iso.low_kill else "#F87171")
            if iso.mid_kill:
                c_mid = QtGui.QColor("#7F1D1D")
            elif iso.vocal_pocket_carve_db < -0.5:
                c_mid = QtGui.QColor("#C084FC")
            else:
                c_mid = QtGui.QColor("#4ADE80")
            c_hi = QtGui.QColor("#7F1D1D" if iso.high_kill else "#38BDF8")
        else:
            c_lo = c_mid = c_hi = QtGui.QColor("#475569")

        stops = (
            (0.0, c_lo),
            (lo_stop, c_lo),
            ((lo_stop + hi_stop) * 0.5, c_mid),
            (hi_stop, c_hi),
            (1.0, c_hi),
        )
        for pos, col in stops:
            grad.setColorAt(pos, col)

        fill_grad = QtGui.QLinearGradient(plot.left(), 0.0, plot.right(), 0.0)
        for pos, col in stops:
            fc = QtGui.QColor(col)
            fc.setAlpha(48 if self._enabled_clip else 16)
            fill_grad.setColorAt(pos, fc)

        painter.setClipRect(plot)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(fill_grad)
        painter.drawPath(fill_path)

        # Glow stroke + crisp core stroke
        if self._enabled_clip:
            glow_pen = QtGui.QPen(QtGui.QBrush(grad), 3.6)
            glow_pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            painter.setOpacity(0.32)
            painter.setPen(glow_pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawPath(curve_path)
            painter.setOpacity(1.0)

        stroke_pen = QtGui.QPen(QtGui.QBrush(grad), 1.8)
        stroke_pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(stroke_pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawPath(curve_path)
        painter.setClipping(False)

        # Draggable FabFilter-style L / M / H frequency handles directly on curve
        if self._enabled_clip:
            node_font = QtGui.QFont("JetBrains Mono", 6)
            node_font.setBold(True)
            painter.setFont(node_font)
            for band_id, short_lbl, _hz, _db, killed, hex_col, pt in self._band_node_specs(plot):
                is_active = band_id == self._drag_band
                is_hover = band_id == self._hovered_band
                accent = QtGui.QColor("#EF4444" if killed else hex_col)
                r = 6.2 if (is_active or is_hover) else 5.0
                if is_active or is_hover:
                    halo = QtGui.QColor(accent)
                    halo.setAlpha(85 if is_active else 55)
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(halo)
                    painter.drawEllipse(pt, r + 4.0, r + 4.0)
                painter.setPen(QtGui.QPen(accent, 1.6))
                painter.setBrush(
                    QtGui.QColor("#451A22")
                    if killed
                    else (accent if is_active else QtGui.QColor("#0F172A"))
                )
                painter.drawEllipse(pt, r, r)
                painter.setPen(QtGui.QColor("#060910" if (is_active and not killed) else "#F8FAFC"))
                painter.drawText(
                    QtCore.QRectF(pt.x() - 6.0, pt.y() - 5.5, 12.0, 11.0),
                    QtCore.Qt.AlignmentFlag.AlignCenter,
                    short_lbl,
                )

            # Compact active tags (HPF / CARVE) in top-right corner
            painter.setFont(font)
            tags: list[tuple[str, str]] = []
            if iso.high_pass_enabled:
                tags.append(("HPF", "#38BDF8"))
            if iso.vocal_pocket_carve_db < -0.5:
                tags.append((f"{iso.vocal_pocket_carve_db:.0f}", "#C084FC"))
            tx = outer.right() - 6.0
            for t_txt, t_col in reversed(tags):
                tw = painter.fontMetrics().horizontalAdvance(t_txt) + 4.0
                painter.setPen(QtGui.QColor(t_col))
                painter.drawText(
                    QtCore.QRectF(tx - tw, outer.top() + 2.0, tw, 12.0),
                    QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                    t_txt,
                )
                tx -= tw + 3.0

        painter.end()


# ---------------------------------------------------------------------------
# 4. Interactive 24-Key Camelot Harmonic Wheel (`CamelotWheelWidget`)
# ---------------------------------------------------------------------------


class CamelotWheelWidget(QtWidgets.QWidget):
    """Interactive concentric 24-key Camelot wheel for instant harmonic visualization & mixing.

    - Outer ring: Major keys ``1B..12B``; Inner ring: Minor keys ``1A..12A``.
    - Left-click any sector to transpose the selected clip to that Camelot key.
    - Shift+click any sector to set the project Master Key directly.
    """

    key_clicked = QtCore.Signal(object)  # CamelotKey (transpose selected clip to this key)
    master_key_clicked = QtCore.Signal(object)  # CamelotKey (set project master key)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: HarmonicMatchBadgeState | None = None
        self._hovered_key: CamelotKey | None = None
        self.setMouseTracking(True)
        self.setMinimumSize(136, 102)
        self.setMaximumHeight(166)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            "Interactive Camelot Wheel: Click a key to transpose active clip "
            "· Shift+Click to set Master Key"
        )

    @property
    def hovered_key(self) -> CamelotKey | None:
        return self._hovered_key

    def set_badge_state(self, state: HarmonicMatchBadgeState) -> None:
        self._state = state
        self.update()

    def _wheel_geometry(self) -> tuple[QtCore.QPointF, float, float, float]:
        rect = QtCore.QRectF(self.rect())
        footer_h = 15.0 if rect.height() >= 142.0 else 0.0
        avail_h = max(40.0, rect.height() - footer_h - 4.0)
        avail_w = max(40.0, rect.width() - 8.0)
        r_outer = min(avail_w, avail_h) * 0.48
        r_mid = r_outer * 0.67
        r_inner = r_outer * 0.36
        cx = rect.center().x()
        cy = rect.top() + 2.0 + avail_h * 0.5
        return (QtCore.QPointF(cx, cy), r_outer, r_mid, r_inner)

    @staticmethod
    def _sector_center_angle_deg(number: int) -> float:
        """Return Qt-style degrees (0 = 3 o'clock, CCW positive) for clock sector 1..12."""
        # 12 at top (90 deg), 1 at 60 deg, 3 at 0 deg, 6 at -90 deg, etc.
        hour = 0 if number == 12 else number
        return 90.0 - float(hour) * 30.0

    def hit_test_key(self, pos: QtCore.QPointF) -> CamelotKey | None:
        center, r_outer, r_mid, r_inner = self._wheel_geometry()
        dx = pos.x() - center.x()
        dy = pos.y() - center.y()
        dist = math.hypot(dx, dy)
        if dist < r_inner or dist > r_outer:
            return None
        ring = CamelotRing.A if dist < r_mid else CamelotRing.B
        # Convert screen angle (Y down) to clock angle from 12 o'clock clockwise
        cw_from_top = (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0
        sector_idx = int((cw_from_top + 15.0) // 30.0) % 12
        number = 12 if sector_idx == 0 else sector_idx
        return CamelotKey(number, ring)

    def _sector_point(
        self, key: CamelotKey, radius: float, center: QtCore.QPointF
    ) -> QtCore.QPointF:
        deg = self._sector_center_angle_deg(key.number)
        rad = math.radians(deg)
        return QtCore.QPointF(
            center.x() + radius * math.cos(rad),
            center.y() - radius * math.sin(rad),
        )

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        hit = self.hit_test_key(event.position())
        if hit != self._hovered_key:
            self._hovered_key = hit
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        if self._hovered_key is not None:
            self._hovered_key = None
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            hit = self.hit_test_key(event.position())
            if hit is not None:
                if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                    self.master_key_clicked.emit(hit)
                elif self._state is None or not self._state.is_unpitched:
                    self.key_clicked.emit(hit)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        outer = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QtGui.QPen(QtGui.QColor("#232B3E"), 1.0))
        painter.setBrush(QtGui.QColor("#111622"))
        painter.drawRoundedRect(outer, 8.0, 8.0)

        center, r_outer, r_mid, r_inner = self._wheel_geometry()
        state = self._state
        target_key = state.target_key if state is not None else None
        source_key = state.source_key if state is not None else None
        landed_key = state.current_landed_key if state is not None else None
        split_plan = (
            state.split_plan
            if (state is not None and state.can_apply_split and state.split_plan is not None)
            else None
        )

        # Draw 24 Camelot sectors (outer B ring + inner A ring)
        label_font = QtGui.QFont("JetBrains Mono", 7)
        label_font.setBold(True)
        painter.setFont(label_font)

        rings = (
            (CamelotRing.B, r_mid + 1.0, r_outer),
            (CamelotRing.A, r_inner, r_mid - 1.0),
        )
        for ring, r0, r1 in rings:
            r_text = 0.5 * (r0 + r1)
            outer_sq = QtCore.QRectF(center.x() - r1, center.y() - r1, 2.0 * r1, 2.0 * r1)
            inner_sq = QtCore.QRectF(center.x() - r0, center.y() - r0, 2.0 * r0, 2.0 * r0)

            for num in range(1, 13):
                ckey = CamelotKey(num, ring)
                deg_c = self._sector_center_angle_deg(num)
                start_deg = deg_c - 13.8
                span_deg = 27.6

                path = QtGui.QPainterPath()
                rad_start = math.radians(start_deg)
                path.moveTo(
                    center.x() + r0 * math.cos(rad_start),
                    center.y() - r0 * math.sin(rad_start),
                )
                path.arcTo(outer_sq, start_deg, span_deg)
                path.arcTo(inner_sq, start_deg + span_deg, -span_deg)
                path.closeSubpath()

                base_col = camelot_sector_color(num)
                is_target = target_key == ckey
                is_compat = target_key is not None and ckey.is_harmonically_compatible(target_key)
                is_landed = landed_key == ckey
                is_source = source_key == ckey
                is_hovered = self._hovered_key == ckey

                fill = QtGui.QColor(base_col)
                if is_target:
                    fill.setAlpha(210)
                    border_col = QtGui.QColor("#7DD3FC")
                    border_w = 1.8
                elif is_landed:
                    fill.setAlpha(185)
                    if state is not None and state.badge_level == "optimal":
                        border_hex = "#34D399"
                    elif state is not None and state.badge_level == "caution":
                        border_hex = "#FBBF24"
                    else:
                        border_hex = "#F87171"
                    border_col = QtGui.QColor(border_hex)
                    border_w = 2.0
                elif is_compat:
                    fill.setAlpha(108)
                    border_col = QtGui.QColor("#34D399")
                    border_w = 1.1
                elif is_hovered:
                    fill.setAlpha(140)
                    border_col = QtGui.QColor("#E2E8F0")
                    border_w = 1.4
                elif is_source:
                    fill.setAlpha(95)
                    border_col = QtGui.QColor("#94A3B8")
                    border_w = 1.2
                else:
                    fill.setAlpha(38)
                    border_col = QtGui.QColor("#1F283B")
                    border_w = 0.7

                painter.setPen(QtGui.QPen(border_col, border_w))
                painter.setBrush(fill)
                painter.drawPath(path)

                # Sector label (e.g. "8A", "12B")
                pt = self._sector_point(ckey, r_text, center)
                txt_col = QtGui.QColor(
                    "#060910"
                    if (is_target or is_landed)
                    else ("#F8FAFC" if (is_compat or is_hovered or is_source) else "#94A3B8")
                )
                painter.setPen(txt_col)
                painter.drawText(
                    QtCore.QRectF(pt.x() - 14.0, pt.y() - 7.0, 28.0, 14.0),
                    QtCore.Qt.AlignmentFlag.AlignCenter,
                    ckey.code,
                )

        # Center hub disc
        hub_r = max(12.0, r_inner - 3.0)
        painter.setPen(QtGui.QPen(QtGui.QColor("#26334D"), 1.2))
        painter.setBrush(QtGui.QColor("#0B0E15"))
        painter.drawEllipse(center, hub_r, hub_r)

        # Transposition arc inside center hub (Source -> Landed or Split convergence)
        if source_key is not None and landed_key is not None and source_key != landed_key:
            p0 = self._sector_point(source_key, hub_r - 2.0, center)
            p1 = self._sector_point(landed_key, hub_r - 2.0, center)
            arc_path = QtGui.QPainterPath(p0)
            arc_path.quadTo(center, p1)
            arc_col = QtGui.QColor(
                "#34D399" if (state and state.is_currently_compatible) else "#FBBF24"
            )
            arc_pen = QtGui.QPen(
                arc_col, 1.8, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap
            )
            painter.setPen(arc_pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawPath(arc_path)
            painter.setBrush(arc_col)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawEllipse(p1, 2.8, 2.8)
        elif split_plan is not None:
            # Show dual split convergence hint toward shared target slot
            v_src = (
                state.split_vocal_source_key
                if state is not None and state.split_vocal_source_key is not None
                else split_plan.vocal_landed_key.transpose(-split_plan.vocal_semitone_shift)
            )
            c_src = (
                state.split_companion_source_key
                if state is not None and state.split_companion_source_key is not None
                else split_plan.instrumental_landed_key.transpose(
                    -split_plan.instrumental_semitone_shift
                )
            )
            shared = split_plan.vocal_landed_key
            p_v = self._sector_point(v_src, hub_r - 2.0, center)
            p_i = self._sector_point(c_src, hub_r - 2.0, center)
            p_s = self._sector_point(shared, hub_r - 2.0, center)
            for start_pt, col_hex in ((p_v, "#F87171"), (p_i, "#38BDF8")):
                ap = QtGui.QPainterPath(start_pt)
                ap.quadTo(center, p_s)
                painter.setPen(QtGui.QPen(QtGui.QColor(col_hex), 1.4, QtCore.Qt.PenStyle.DashLine))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawPath(ap)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor("#34D399"))
            painter.drawEllipse(p_s, 3.0, 3.0)

        # Center hub text inside a crisp translucent obsidian badge so arcs never clash with label
        center_font = QtGui.QFont("JetBrains Mono", 8)
        center_font.setBold(True)
        painter.setFont(center_font)
        if self._hovered_key is not None:
            hub_txt = self._hovered_key.code
            hub_col = QtGui.QColor("#F8FAFC")
            hub_border = QtGui.QColor("#38BDF8")
        elif target_key is not None:
            hub_txt = target_key.code
            hub_col = QtGui.QColor("#7DD3FC")
            hub_border = QtGui.QColor("#1D4E6B")
        else:
            hub_txt = "KEY"
            hub_col = QtGui.QColor("#64748B")
            hub_border = QtGui.QColor("#232C40")
        pill_w = min(hub_r * 1.65, 30.0)
        pill_h = 15.0
        hub_pill = QtCore.QRectF(
            center.x() - 0.5 * pill_w,
            center.y() - 0.5 * pill_h,
            pill_w,
            pill_h,
        )
        painter.setPen(QtGui.QPen(hub_border, 1.0))
        painter.setBrush(QtGui.QColor(9, 13, 22, 225))
        painter.drawRoundedRect(hub_pill, 6.0, 6.0)
        painter.setPen(hub_col)
        painter.drawText(hub_pill, QtCore.Qt.AlignmentFlag.AlignCenter, hub_txt)

        # Bottom micro-status line (shows hovered key interval or legend when height allows)
        if outer.height() >= 142.0:
            foot_font = QtGui.QFont("Inter", 8)
            painter.setFont(foot_font)
            foot_rect = QtCore.QRectF(
                outer.left() + 6.0, outer.bottom() - 16.0, outer.width() - 12.0, 14.0
            )
            if state is not None and state.is_unpitched:
                if self._hovered_key is not None:
                    hk = self._hovered_key
                    minor = "m" if hk.ring is CamelotRing.A else ""
                    foot_txt = (
                        f"{hk.code} {hk.canonical_tonic}{minor} · Shift+Click = Master "
                        "(Drums unpitched)"
                    )
                    painter.setPen(QtGui.QColor("#E2E8F0"))
                else:
                    foot_txt = "Drums unpitched · Shift+Click = Master"
                    painter.setPen(QtGui.QColor("#7C8CA8"))
            elif self._hovered_key is not None:
                hk = self._hovered_key
                minor = "m" if hk.ring is CamelotRing.A else ""
                if source_key is not None:
                    delta = source_key.semitones_to(hk)
                    foot_txt = (
                        f"{hk.code} {hk.canonical_tonic}{minor} ({delta:+d} st) · Click to shift"
                    )
                else:
                    foot_txt = f"{hk.code} {hk.canonical_tonic}{minor} · Shift+Click = Master"
                painter.setPen(QtGui.QColor("#E2E8F0"))
            else:
                foot_txt = "Click sector to transpose · Shift = Master"
                painter.setPen(QtGui.QColor("#7C8CA8"))
            painter.drawText(foot_rect, QtCore.Qt.AlignmentFlag.AlignCenter, foot_txt)

        painter.end()


# ---------------------------------------------------------------------------
# 5. Studio Stereo Peak-Hold Level Meter with dBFS Scale & Clip LED
# ---------------------------------------------------------------------------


class StereoLevelMeterWidget(QtWidgets.QWidget):
    """Studio L/R segmented peak-hold LED meter with dBFS ticks and clip indicator."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._left_level: float = 0.0
        self._right_level: float = 0.0
        self._left_peak: float = 0.0
        self._right_peak: float = 0.0
        self._clipped: bool = False
        self.setMinimumSize(164, 36)
        self.setMaximumHeight(36)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.setToolTip("Master Stereo Output Peak Meter (L / R · click to clear peak/clip hold)")

    @property
    def is_clipped(self) -> bool:
        return self._clipped

    def set_levels(self, left_norm: float, right_norm: float) -> None:
        l_raw = float(left_norm)
        r_raw = float(right_norm)
        l_clamped = 0.0 if not math.isfinite(l_raw) else max(0.0, min(1.0, l_raw))
        r_clamped = 0.0 if not math.isfinite(r_raw) else max(0.0, min(1.0, r_raw))
        self._left_level = l_clamped
        self._right_level = r_clamped
        self._left_peak = max(l_clamped, self._left_peak * 0.94)
        self._right_peak = max(r_clamped, self._right_peak * 0.94)
        if l_clamped >= 0.98 or r_clamped >= 0.98:
            self._clipped = True
        self.update()

    def reset(self) -> None:
        self._left_level = 0.0
        self._right_level = 0.0
        self._left_peak = 0.0
        self._right_peak = 0.0
        self._clipped = False
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._left_peak = self._left_level
            self._right_peak = self._right_level
            self._clipped = False
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

        painter.setPen(QtGui.QPen(QtGui.QColor("#232C40"), 1.0))
        painter.setBrush(QtGui.QColor("#090C12"))
        painter.drawRoundedRect(rect, 5.0, 5.0)

        label_w = 13.0
        peak_txt_w = 30.0
        clip_w = 8.0
        meter_x = rect.left() + label_w + 2.0
        meter_w = max(12.0, rect.width() - label_w - clip_w - peak_txt_w - 12.0)
        bar_h = 6.0
        top_y = rect.top() + 4.5
        bot_y = top_y + bar_h + 3.0

        lbl_font = QtGui.QFont("JetBrains Mono", 6)
        lbl_font.setBold(True)
        painter.setFont(lbl_font)
        painter.setPen(QtGui.QColor("#7C8CA8"))
        painter.drawText(
            QtCore.QRectF(rect.left() + 2.0, top_y - 1.0, label_w, bar_h + 2.0),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            "L",
        )
        painter.drawText(
            QtCore.QRectF(rect.left() + 2.0, bot_y - 1.0, label_w, bar_h + 2.0),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            "R",
        )

        segments = 22
        gap = 1.5
        seg_w = max(2.0, (meter_w - gap * (segments - 1)) / float(segments))

        for y_pos, level, peak in (
            (top_y, self._left_level, self._left_peak),
            (bot_y, self._right_level, self._right_peak),
        ):
            lit = round(level * segments)
            peak_idx = round(peak * segments) - 1
            for i in range(segments):
                sx = meter_x + i * (seg_w + gap)
                frac = float(i + 1) / float(segments)
                if frac <= 0.65:
                    on_col = QtGui.QColor("#10B981")
                    off_col = QtGui.QColor("#11211D")
                elif frac <= 0.85:
                    on_col = QtGui.QColor("#F59E0B")
                    off_col = QtGui.QColor("#241E11")
                else:
                    on_col = QtGui.QColor("#EF4444")
                    off_col = QtGui.QColor("#291318")

                is_on = i < lit
                is_peak = i == peak_idx and peak > 0.04
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(on_col.lighter(128) if is_peak else (on_col if is_on else off_col))
                painter.drawRoundedRect(QtCore.QRectF(sx, y_pos, seg_w, bar_h), 1.2, 1.2)

        # Clip LED pill + live numeric peak dBFS readout on right
        clip_x = meter_x + meter_w + 4.0
        clip_rect = QtCore.QRectF(
            clip_x,
            top_y,
            clip_w,
            bar_h * 2.0 + 3.0,
        )
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor("#EF4444" if self._clipped else "#1E2536"))
        painter.drawRoundedRect(clip_rect, 2.0, 2.0)

        peak_val = max(self._left_peak, self._right_peak)
        if self._clipped:
            peak_label = "CLIP"
            peak_col = QtGui.QColor("#F87171")
        elif peak_val <= 1e-4:
            peak_label = "-\u221e"
            peak_col = QtGui.QColor("#64748B")
        else:
            db_val = max(-48.0, min(0.0, 20.0 * math.log10(peak_val)))
            peak_label = f"{db_val:.1f}"
            peak_col = QtGui.QColor("#FBBF24" if db_val >= -6.0 else "#94A3B8")
        painter.setFont(lbl_font)
        painter.setPen(peak_col)
        painter.drawText(
            QtCore.QRectF(clip_rect.right() + 2.0, top_y, peak_txt_w, bar_h * 2.0 + 3.0),
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
            peak_label,
        )

        # Micro dBFS scale ticks along bottom edge with generous clearance
        scale_font = QtGui.QFont("JetBrains Mono", 6)
        painter.setFont(scale_font)
        painter.setPen(QtGui.QColor("#64748B"))
        scale_y = bot_y + bar_h + 2.5
        for frac, txt in ((0.25, "-24"), (0.55, "-12"), (0.80, "-6"), (0.98, "0")):
            tx = meter_x + frac * meter_w
            painter.drawText(
                QtCore.QRectF(tx - 10.0, scale_y, 20.0, 11.0),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                txt,
            )

        painter.end()


# ---------------------------------------------------------------------------
# 6. Interactive Bird's-Eye Timeline Overview Minimap (`TimelineMinimapBar`)
# ---------------------------------------------------------------------------


class TimelineMinimapBar(QtWidgets.QWidget):
    """Bird's-eye overview scrubber & zoom lens synchronized with the WebGPU timeline."""

    pan_start_requested = QtCore.Signal(float)  # new viewport start_frame
    viewport_range_requested = QtCore.Signal(float, float)  # (start_frame, end_frame)
    zoom_fit_requested = QtCore.Signal()

    _HANDLE_HIT_PX: Final[float] = 7.0

    def __init__(
        self, *, header_width_px: float = 132.0, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._header_width_px = float(header_width_px)
        self._manifest: MashupProjectManifest | None = None
        self._max_frames: float = 48_000.0 * 60.0
        self._vis_start: float = 0.0
        self._vis_end: float = 48_000.0 * 30.0
        self._playhead_frame: float = 0.0
        self._loop_enabled: bool = False
        self._loop_start: float = 0.0
        self._loop_end: float = 0.0
        self._ref_track_id: str | None = None
        self._ref_clip_offset_frames: int | None = None
        self._drag_mode: str = "idle"  # "idle" | "move" | "resize_left" | "resize_right"
        self._drag_offset_frames: float = 0.0
        self._hovered_zone: str = "none"

        self.setFixedHeight(26)
        self.setMouseTracking(True)
        self.setToolTip(
            "Timeline Overview Minimap: Drag cyan lens to pan · Drag edges to zoom · "
            "Double-click to Fit"
        )

    def sync_state(
        self,
        manifest: MashupProjectManifest,
        *,
        max_timeline_frames: float,
        visible_start_frame: float,
        visible_end_frame: float,
        playhead_frame: int,
        loop_enabled: bool = False,
        loop_start_frame: int = 0,
        loop_end_frame: int = 0,
        ref_track_id: str | None = None,
        ref_clip_offset_frames: int | None = None,
    ) -> None:
        self._manifest = manifest
        self._max_frames = max(1.0, float(max_timeline_frames))
        self._vis_start = max(0.0, float(visible_start_frame))
        self._vis_end = max(self._vis_start + 1.0, float(visible_end_frame))
        self._playhead_frame = max(0.0, float(playhead_frame))
        self._loop_enabled = bool(loop_enabled) and (loop_end_frame > loop_start_frame)
        self._loop_start = max(0.0, float(loop_start_frame))
        self._loop_end = max(0.0, float(loop_end_frame))
        self._ref_track_id = ref_track_id
        self._ref_clip_offset_frames = (
            int(ref_clip_offset_frames) if ref_clip_offset_frames is not None else None
        )
        self.update()

    def _track_rect(self) -> QtCore.QRectF:
        left = min(self._header_width_px, max(0.0, float(self.width()) - 40.0))
        return QtCore.QRectF(
            left + 2.0,
            2.0,
            max(10.0, float(self.width()) - left - 4.0),
            float(self.height()) - 4.0,
        )

    def _frame_to_x(self, frame: float, tr: QtCore.QRectF) -> float:
        frac = max(0.0, min(1.0, frame / self._max_frames))
        return tr.left() + frac * tr.width()

    def _x_to_frame(self, x: float, tr: QtCore.QRectF) -> float:
        frac = max(0.0, min(1.0, (x - tr.left()) / max(1.0, tr.width())))
        return frac * self._max_frames

    def _lens_edges_px(self, tr: QtCore.QRectF) -> tuple[float, float]:
        x0 = self._frame_to_x(self._vis_start, tr)
        x1 = self._frame_to_x(min(self._max_frames, self._vis_end), tr)
        min_w = min(14.0, tr.width())
        if x1 - x0 < min_w:
            mid = 0.5 * (x0 + x1)
            x1 = min(tr.right(), mid + 0.5 * min_w)
            x0 = max(tr.left(), x1 - min_w)
            x1 = min(tr.right(), x0 + min_w)
        return (x0, x1)

    def _effective_handle_hit_px(self, x0: float, x1: float) -> float:
        lens_w = x1 - x0
        if lens_w <= 16.0:
            return 0.0
        return min(self._HANDLE_HIT_PX, max(2.0, lens_w * 0.25))

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        tr = self._track_rect()
        px = float(event.position().x())
        if px < tr.left():
            self.zoom_fit_requested.emit()
            event.accept()
            return

        x0, x1 = self._lens_edges_px(tr)
        handle_px = self._effective_handle_hit_px(x0, x1)
        if handle_px > 0.0 and abs(px - x0) <= handle_px:
            self._drag_mode = "resize_left"
        elif handle_px > 0.0 and abs(px - x1) <= handle_px:
            self._drag_mode = "resize_right"
        elif x0 <= px <= x1:
            self._drag_mode = "move"
            self._drag_offset_frames = self._x_to_frame(px, tr) - self._vis_start
        else:
            # Click outside lens centers viewport there and enters smooth drag-pan
            span = self._vis_end - self._vis_start
            clicked_frame = self._x_to_frame(px, tr)
            new_start = max(0.0, min(max(0.0, self._max_frames - span), clicked_frame - 0.5 * span))
            self._drag_mode = "move"
            self._drag_offset_frames = 0.5 * span
            self.pan_start_requested.emit(new_start)
        event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.zoom_fit_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        tr = self._track_rect()
        px = float(event.position().x())
        if self._drag_mode == "idle":
            x0, x1 = self._lens_edges_px(tr)
            handle_px = self._effective_handle_hit_px(x0, x1)
            if px < tr.left():
                self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                self._hovered_zone = "label"
            elif handle_px > 0.0 and (abs(px - x0) <= handle_px or abs(px - x1) <= handle_px):
                self.setCursor(QtCore.Qt.CursorShape.SizeHorCursor)
                self._hovered_zone = "edge"
            elif x0 <= px <= x1:
                self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
                self._hovered_zone = "lens"
            else:
                self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
                self._hovered_zone = "track"
            return

        frame = self._x_to_frame(px, tr)
        min_span = max(4800.0, self._max_frames * 0.01)
        if self._drag_mode == "move":
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
            span = self._vis_end - self._vis_start
            new_start = max(
                0.0,
                min(max(0.0, self._max_frames - span), frame - self._drag_offset_frames),
            )
            self.pan_start_requested.emit(new_start)
        elif self._drag_mode == "resize_left":
            new_start = max(0.0, min(self._vis_end - min_span, frame))
            self.viewport_range_requested.emit(new_start, self._vis_end)
        elif self._drag_mode == "resize_right":
            new_end = min(self._max_frames, max(self._vis_start + min_span, frame))
            self.viewport_range_requested.emit(self._vis_start, new_end)
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_mode != "idle" and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_mode = "idle"
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        if self._drag_mode == "idle":
            self._hovered_zone = "none"
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        super().leaveEvent(event)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        full = QtCore.QRectF(self.rect())
        painter.fillRect(full, QtGui.QColor("#0D1119"))
        painter.setPen(QtGui.QPen(QtGui.QColor("#1F2637"), 1.0))
        painter.drawLine(QtCore.QPointF(0.0, 0.5), QtCore.QPointF(full.width(), 0.5))

        tr = self._track_rect()
        hdr_rect = QtCore.QRectF(0.0, 1.0, max(0.0, tr.left() - 2.0), full.height() - 1.0)

        # Left overview label & live zoom percentage
        vis_span = max(1.0, self._vis_end - self._vis_start)
        zoom_pct = min(9999, max(1, round((self._max_frames / vis_span) * 100.0)))
        font = QtGui.QFont("JetBrains Mono", 8)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#7C8CA8"))
        painter.drawText(
            hdr_rect.adjusted(10.0, 0.0, -8.0, 0.0),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            f"MAP · {zoom_pct}%",
        )

        # Overview track trough
        painter.setPen(QtGui.QPen(QtGui.QColor("#1E2638"), 1.0))
        painter.setBrush(QtGui.QColor("#080B11"))
        painter.drawRoundedRect(tr, 4.0, 4.0)

        manifest = self._manifest
        if manifest is not None:
            # 1. Phrase blocks along top 5px strip (honoring reference track & clip offset)
            ref_track = None
            if self._ref_track_id is not None:
                ref_track = next(
                    (t for t in manifest.tracks if t.track_id == self._ref_track_id),
                    None,
                )
            if ref_track is None or not ref_track.phrases:
                ref_track = next((t for t in manifest.tracks if t.phrases), None)
            if ref_track is not None:
                ref_slip = ref_track.beat_grid.slip_offset_frames if ref_track.beat_grid else 0
                if (
                    self._ref_clip_offset_frames is not None
                    and ref_track.track_id == self._ref_track_id
                ):
                    ref_clip_off = self._ref_clip_offset_frames
                else:
                    offsets = [
                        c.timeline_offset_frames
                        for c in manifest.clips
                        if c.track_id == ref_track.track_id
                    ]
                    ref_clip_off = min(offsets) if offsets else 0
                ref_shift = ref_clip_off + ref_slip
                for phrase in ref_track.phrases:
                    if phrase.end_frame + ref_shift <= 0:
                        continue
                    px0 = self._frame_to_x(float(max(0, phrase.start_frame + ref_shift)), tr)
                    px1 = self._frame_to_x(float(phrase.end_frame + ref_shift), tr)
                    if px1 - px0 < 1.5:
                        continue
                    col = _rgba_tuple_to_qcolor(
                        PHRASE_COLORS_RGBA.get(phrase.label, (0.35, 0.45, 0.65, 0.9)),
                        alpha_mul=0.72,
                    )
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(col)
                    painter.drawRoundedRect(
                        QtCore.QRectF(px0 + 0.5, tr.top() + 2.0, max(1.0, px1 - px0 - 1.0), 4.0),
                        1.5,
                        1.5,
                    )

            # 2. Stem clip activity bars in middle strip
            n_clips = len(manifest.clips)
            if n_clips > 0:
                clip_area_top = tr.top() + 8.0
                clip_area_h = max(6.0, tr.height() - 10.0)
                row_h = max(2.2, min(4.0, clip_area_h / float(min(n_clips, 5))))
                any_solo = any(c.solo for c in manifest.clips)
                for idx, clip in enumerate(manifest.clips):
                    tmap = ClipTimeMap.from_clip(clip)
                    cx0 = self._frame_to_x(float(tmap.active_timeline_start_frame), tr)
                    cx1 = self._frame_to_x(float(tmap.active_timeline_end_frame), tr)
                    if cx1 - cx0 < 1.0:
                        continue
                    row_idx = idx % min(n_clips, 5)
                    cy = clip_area_top + float(row_idx) * (clip_area_h / float(min(n_clips, 5)))
                    eff_muted = clip.muted or (any_solo and not clip.solo)
                    c_col = _rgba_tuple_to_qcolor(
                        STEM_BADGE_COLORS_RGBA.get(clip.stem_kind, (0.45, 0.72, 0.96, 1.0)),
                        alpha_mul=0.28 if eff_muted else 0.78,
                    )
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.setBrush(c_col)
                    painter.drawRoundedRect(
                        QtCore.QRectF(cx0, cy, max(1.5, cx1 - cx0), row_h),
                        1.0,
                        1.0,
                    )

            # 3. Cue marker ticks (tempo_automation-aware)
            if manifest.cue_markers:
                for cue in manifest.cue_markers:
                    cue_frame = master_beat_to_timeline_frame(
                        cue.position_beats,
                        sample_rate_hz=manifest.sample_rate_hz,
                        master_bpm=manifest.master_bpm,
                        tempo_automation=manifest.tempo_automation,
                    )
                    qx = self._frame_to_x(cue_frame, tr)
                    painter.setPen(QtGui.QPen(QtGui.QColor(cue.color_hex), 1.4))
                    painter.drawLine(
                        QtCore.QPointF(qx, tr.top() + 1.0),
                        QtCore.QPointF(qx, tr.bottom() - 1.0),
                    )

        # 4. Active loop region band
        if self._loop_enabled:
            lx0 = self._frame_to_x(self._loop_start, tr)
            lx1 = self._frame_to_x(self._loop_end, tr)
            if lx1 > lx0 + 1.0:
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(QtGui.QColor(16, 185, 129, 55))
                painter.drawRect(QtCore.QRectF(lx0, tr.top() + 1.0, lx1 - lx0, tr.height() - 2.0))

        # 5. Translucent viewport lens box with left/right zoom handles
        vx0, vx1 = self._lens_edges_px(tr)
        lens_w = max(0.0, min(tr.width(), max(min(12.0, tr.width()), vx1 - vx0)))
        lens_x = max(tr.left(), min(tr.right() - lens_w, vx0))
        lens_rect = QtCore.QRectF(lens_x, tr.top() + 1.0, lens_w, tr.height() - 2.0)
        painter.setPen(QtGui.QPen(QtGui.QColor("#38BDF8"), 1.4))
        painter.setBrush(QtGui.QColor(56, 189, 248, 34))
        painter.drawRoundedRect(lens_rect, 3.0, 3.0)

        # Crisp resize grip bars on left/right inside lens
        if lens_rect.width() >= 8.0:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor("#7DD3FC"))
            grip_h = lens_rect.height() - 8.0
            painter.drawRoundedRect(
                QtCore.QRectF(lens_rect.left() + 1.5, lens_rect.top() + 4.0, 2.0, grip_h), 1.0, 1.0
            )
            painter.drawRoundedRect(
                QtCore.QRectF(lens_rect.right() - 3.5, lens_rect.top() + 4.0, 2.0, grip_h),
                1.0,
                1.0,
            )

        # 6. Playhead needle
        ph_x = self._frame_to_x(self._playhead_frame, tr)
        painter.setPen(QtGui.QPen(QtGui.QColor("#F43F5E"), 1.6))
        painter.drawLine(QtCore.QPointF(ph_x, tr.top()), QtCore.QPointF(ph_x, tr.bottom()))

        painter.end()


# ---------------------------------------------------------------------------
# 7. Color-Coded Camelot Pill Delegate (`CamelotBadgeDelegate`)
# ---------------------------------------------------------------------------


class CamelotBadgeDelegate(QtWidgets.QStyledItemDelegate):
    """Paints Camelot column values (``8A``, ``12B``) as high-contrast harmonic pill badges."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._master_key: CamelotKey | None = None

    def set_master_key(self, master_key: CamelotKey | None) -> None:
        self._master_key = master_key

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        text = str(index.data(int(QtCore.Qt.ItemDataRole.DisplayRole)) or "").strip()
        if not text or text == "\u2014":
            super().paint(painter, option, index)
            return

        try:
            ckey = CamelotKey.parse(text)
        except (ContractValidationError, ValueError):
            super().paint(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        # Draw standard row selection/hover background first
        style = (
            option.widget.style() if option.widget is not None else QtWidgets.QApplication.style()
        )
        if style is not None:
            opt_bg = QtWidgets.QStyleOptionViewItem(option)
            opt_bg.text = ""
            style.drawControl(
                QtWidgets.QStyle.ControlElement.CE_ItemViewItem,
                opt_bg,
                painter,
                option.widget,
            )

        rect = QtCore.QRectF(option.rect)
        pill_w = max(4.0, min(rect.width() - 8.0, 42.0))
        pill_h = max(4.0, min(rect.height() - 6.0, 20.0))
        pill = QtCore.QRectF(
            rect.center().x() - pill_w * 0.5,
            rect.center().y() - pill_h * 0.5,
            pill_w,
            pill_h,
        )

        sector_col = camelot_sector_color(ckey.number)
        is_exact_master = self._master_key is not None and ckey == self._master_key
        is_compat = self._master_key is not None and ckey.is_harmonically_compatible(
            self._master_key
        )

        fill = QtGui.QColor(sector_col)
        if is_exact_master:
            fill.setAlpha(68)
            border = QtGui.QColor("#38BDF8")
            text_col = QtGui.QColor("#F8FAFC")
            border_w = 1.5
        elif is_compat:
            fill.setAlpha(52)
            border = QtGui.QColor("#34D399")
            text_col = QtGui.QColor("#ECFDF5")
            border_w = 1.25
        else:
            fill.setAlpha(24)
            border = QtGui.QColor(sector_col)
            border.setAlpha(95)
            text_col = QtGui.QColor("#CBD5E1")
            border_w = 0.9

        painter.setPen(QtGui.QPen(border, border_w))
        painter.setBrush(fill)
        painter.drawRoundedRect(pill, 6.0, 6.0)

        font = QtGui.QFont("JetBrains Mono", 9)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(text_col)
        painter.drawText(pill, QtCore.Qt.AlignmentFlag.AlignCenter, ckey.code)
        painter.restore()


# ---------------------------------------------------------------------------
# 8. Non-Blocking Floating Studio Toast Notification (`StudioToastOverlay`)
# ---------------------------------------------------------------------------


class StudioToastOverlay(QtWidgets.QFrame):
    """Sleek floating toast anchored inside the timeline workspace (Linear/Sonner style)."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StudioToastCard")
        self.setProperty("severity", "info")
        self.setVisible(False)
        self._action_callback: Callable[[], None] | None = None

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 10, 8)
        lay.setSpacing(10)

        self._dot = QtWidgets.QLabel("\u25cf", self)
        self._dot.setObjectName("ToastDot")
        lay.addWidget(self._dot)

        self._msg_label = QtWidgets.QLabel("", self)
        self._msg_label.setObjectName("ToastMessage")
        lay.addWidget(self._msg_label, stretch=1)

        self._action_btn = QtWidgets.QPushButton("", self)
        self._action_btn.setObjectName("MiniActionButton")
        self._action_btn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._action_btn.setVisible(False)
        lay.addWidget(self._action_btn)

        self._hide_timer = QtCore.QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.dismiss)

        self._action_btn.clicked.connect(self._on_action_clicked)

    @property
    def message_text(self) -> str:
        return self._msg_label.text()

    def show_toast(
        self,
        message: str,
        *,
        severity: str = "info",
        duration_ms: int = 3200,
        action_label: str | None = None,
        action_callback: Callable[[], None] | None = None,
    ) -> None:
        self._msg_label.setText(message)
        self.setProperty("severity", severity)
        dot_colors = {
            "ok": "#34D399",
            "info": "#38BDF8",
            "warn": "#FBBF24",
            "error": "#F87171",
        }
        self._dot.setStyleSheet(f"color: {dot_colors.get(severity, '#38BDF8')}; font-size: 10px;")
        st = self.style()
        if st is not None:
            st.unpolish(self)
            st.polish(self)

        self._action_callback = action_callback
        has_action = bool(action_label and action_callback is not None)
        self._action_btn.setText(action_label or "")
        self._action_btn.setVisible(has_action)

        self.adjustSize()
        self.reposition()
        self.setVisible(True)
        self.raise_()
        self._hide_timer.start(max(600, int(duration_ms)))

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        hint = self.sizeHint()
        max_w = max(220, min(460, parent.width() - 32))
        w = min(max_w, max(200, hint.width() + 8))
        h = max(34, hint.height())
        x = max(12, parent.width() - w - 16)
        y = max(12, parent.height() - h - 14)
        self.setGeometry(x, y, w, h)

    def dismiss(self) -> None:
        self._hide_timer.stop()
        self._action_callback = None
        self.setVisible(False)

    def _on_action_clicked(self) -> None:
        cb = self._action_callback
        self.dismiss()
        if cb is not None:
            cb()


# ---------------------------------------------------------------------------
# 9. Keyboard-First Studio Command Palette (`Ctrl+K`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CommandPaletteItem:
    """Single executable action displayed inside :class:`StudioCommandPaletteDialog`."""

    command_id: str
    title: str
    category: str
    callback: Callable[[], object]
    shortcut: str = ""
    keywords: str = ""
    subtitle: str = ""
    enabled: bool = True


def _fuzzy_score_command(query: str, item: CommandPaletteItem) -> int | None:
    """Score a command against ``query`` (higher is better; ``None`` means no match)."""
    q = query.strip().lower()
    if not q:
        return 100
    haystack = f"{item.title} {item.category} {item.subtitle} {item.keywords}".lower()
    title_l = item.title.lower()
    if title_l == q:
        return 1000
    if title_l.startswith(q):
        return 800
    if q in title_l:
        return 600
    if q in haystack:
        return 420

    # Token AND match (e.g. "split key" or "jump drop")
    tokens = [t for t in q.split() if t]
    if len(tokens) > 1 and all(tok in haystack for tok in tokens):
        return 340

    # Subsequence fuzzy match across title+category
    pos = 0
    consecutive = 0
    bonus = 0
    for ch in q:
        found = haystack.find(ch, pos)
        if found < 0:
            return None
        if found == pos:
            consecutive += 1
            bonus += 12 * consecutive
        else:
            consecutive = 0
        pos = found + 1
    return 100 + bonus - min(90, pos)


class _CommandRowDelegate(QtWidgets.QStyledItemDelegate):
    """Draws sleek Linear/Raycast-style command rows with category badge & shortcut keycaps."""

    _CATEGORY_COLORS: Final[dict[str, str]] = {
        "Transport": "#34D399",
        "Harmony": "#C084FC",
        "Timeline": "#38BDF8",
        "Isolator": "#FB923C",
        "Stems": "#F472B6",
        "Jump": "#FACC15",
        "Project": "#94A3B8",
        "View": "#60A5FA",
    }

    def sizeHint(
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtCore.QSize:
        return QtCore.QSize(max(200, option.rect.width()), 40)

    def paint(
        self,
        painter: QtGui.QPainter,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> None:
        item = index.data(int(QtCore.Qt.ItemDataRole.UserRole))
        if not isinstance(item, CommandPaletteItem):
            super().paint(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        rect = QtCore.QRectF(option.rect).adjusted(4.0, 2.0, -4.0, -2.0)
        selected = bool(option.state & QtWidgets.QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.StateFlag.State_MouseOver)

        if selected:
            painter.setPen(QtGui.QPen(QtGui.QColor("#38BDF8"), 1.0))
            painter.setBrush(QtGui.QColor("#1A2842"))
            painter.drawRoundedRect(rect, 6.0, 6.0)
        elif hovered:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor("#161E2E"))
            painter.drawRoundedRect(rect, 6.0, 6.0)

        # Category badge pill on left
        cat_hex = self._CATEGORY_COLORS.get(item.category, "#94A3B8")
        cat_col = QtGui.QColor(cat_hex)
        cat_bg = QtGui.QColor(cat_col)
        cat_bg.setAlpha(32)
        cat_rect = QtCore.QRectF(rect.left() + 8.0, rect.center().y() - 9.0, 66.0, 18.0)
        painter.setPen(QtGui.QPen(cat_col, 0.9))
        painter.setBrush(cat_bg)
        painter.drawRoundedRect(cat_rect, 4.0, 4.0)

        cat_font = QtGui.QFont("Inter", 8)
        cat_font.setBold(True)
        painter.setFont(cat_font)
        painter.setPen(cat_col)
        painter.drawText(cat_rect, QtCore.Qt.AlignmentFlag.AlignCenter, item.category)

        # Shortcut keycap on far right
        right_edge = rect.right() - 10.0
        if item.shortcut:
            sc_font = QtGui.QFont("JetBrains Mono", 8)
            sc_font.setBold(True)
            painter.setFont(sc_font)
            sc_w = painter.fontMetrics().horizontalAdvance(item.shortcut) + 14.0
            sc_rect = QtCore.QRectF(right_edge - sc_w, rect.center().y() - 10.0, sc_w, 20.0)
            painter.setPen(QtGui.QPen(QtGui.QColor("#334155"), 1.0))
            painter.setBrush(QtGui.QColor("#0B0F18"))
            painter.drawRoundedRect(sc_rect, 4.0, 4.0)
            painter.setPen(QtGui.QColor("#CBD5E1"))
            painter.drawText(sc_rect, QtCore.Qt.AlignmentFlag.AlignCenter, item.shortcut)
            right_edge = sc_rect.left() - 10.0

        # Title + optional muted subtitle
        text_x = cat_rect.right() + 10.0
        text_w = max(40.0, right_edge - text_x)
        title_font = QtGui.QFont("Inter", 10)
        title_font.setBold(selected)
        painter.setFont(title_font)
        painter.setPen(QtGui.QColor("#F8FAFC" if item.enabled else "#64748B"))
        elided_title = painter.fontMetrics().elidedText(
            item.title, QtCore.Qt.TextElideMode.ElideRight, int(text_w)
        )
        if item.subtitle:
            painter.drawText(
                QtCore.QRectF(text_x, rect.top() + 3.0, text_w, 18.0),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                elided_title,
            )
            sub_font = QtGui.QFont("Inter", 8)
            painter.setFont(sub_font)
            painter.setPen(QtGui.QColor("#7C8CA8"))
            elided_sub = painter.fontMetrics().elidedText(
                item.subtitle, QtCore.Qt.TextElideMode.ElideRight, int(text_w)
            )
            painter.drawText(
                QtCore.QRectF(text_x, rect.top() + 19.0, text_w, 15.0),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                elided_sub,
            )
        else:
            painter.drawText(
                QtCore.QRectF(text_x, rect.top(), text_w, rect.height()),
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                elided_title,
            )

        painter.restore()


class StudioCommandPaletteDialog(QtWidgets.QDialog):
    """Keyboard-first ``Ctrl+K`` fuzzy studio command palette (Linear / Raycast inspired)."""

    def __init__(
        self,
        commands: Sequence[CommandPaletteItem],
        *,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Studio Command Palette")
        self.setMinimumSize(580, 444)
        self.resize(620, 476)
        self.setObjectName("CommandPaletteDialog")

        self._all_commands: list[CommandPaletteItem] = list(commands)
        self._filtered: list[CommandPaletteItem] = []
        self._executed_command_id: str | None = None
        self._active_category: str = "All"

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(8)

        # Top search strip with ESC badge
        search_frame = QtWidgets.QFrame(self)
        search_frame.setObjectName("SectionCard")
        s_lay = QtWidgets.QHBoxLayout(search_frame)
        s_lay.setContentsMargins(10, 6, 10, 6)
        s_lay.setSpacing(8)

        prompt_lbl = QtWidgets.QLabel("\u2318", search_frame)
        prompt_lbl.setStyleSheet("color: #38BDF8; font-size: 14px; font-weight: 800;")
        s_lay.addWidget(prompt_lbl)

        self._search_edit = QtWidgets.QLineEdit(search_frame)
        self._search_edit.setPlaceholderText(
            "Type a command, phrase, EQ preset, or key action (e.g. 'split', 'loop', 'export')..."
        )
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.setStyleSheet(
            "border: none; background: transparent; font-size: 13px; padding: 2px;"
        )
        s_lay.addWidget(self._search_edit, stretch=1)

        esc_pill = QtWidgets.QLabel("ESC", search_frame)
        esc_pill.setObjectName("CountPill")
        s_lay.addWidget(esc_pill)
        root.addWidget(search_frame)

        # Raycast-inspired quick category filter chips (click or press Tab to cycle)
        categories: list[str] = ["All"]
        for cmd in self._all_commands:
            if cmd.category and cmd.category not in categories:
                categories.append(cmd.category)
        self._categories: tuple[str, ...] = tuple(categories)
        self._category_buttons: dict[str, QtWidgets.QPushButton] = {}
        chip_row = QtWidgets.QHBoxLayout()
        chip_row.setContentsMargins(2, 0, 2, 0)
        chip_row.setSpacing(4)
        for cat in self._categories:
            cbtn = QtWidgets.QPushButton(cat, self)
            cbtn.setObjectName("PresetChip")
            cbtn.setCheckable(True)
            cbtn.setChecked(cat == "All")
            cbtn.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            cbtn.clicked.connect(lambda _chk=False, c=cat: self.set_active_category(c))
            chip_row.addWidget(cbtn)
            self._category_buttons[cat] = cbtn
        chip_row.addStretch(1)
        root.addLayout(chip_row)

        # Results list (exact 8 full 40px rows + smooth pixel scrolling = zero half-clipped row)
        self._list_widget = QtWidgets.QListWidget(self)
        self._list_widget.setObjectName("CommandPaletteList")
        self._list_widget.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._list_widget.setItemDelegate(_CommandRowDelegate(self._list_widget))
        self._list_widget.setMouseTracking(True)
        self._list_widget.setVerticalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self._list_widget.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_widget.setStyleSheet(
            "QListWidget { background-color: #0B0E15; border: 1px solid #222B3F; "
            "border-radius: 8px; padding: 4px; outline: none; }"
        )
        root.addWidget(self._list_widget, stretch=1)

        # Footer hints
        foot = QtWidgets.QHBoxLayout()
        foot.setContentsMargins(2, 0, 2, 0)
        self._count_lbl = QtWidgets.QLabel("", self)
        self._count_lbl.setObjectName("MutedLabel")
        foot.addWidget(self._count_lbl)
        foot.addStretch(1)
        hint_lbl = QtWidgets.QLabel(
            "Tab Category  \u00b7  \u2191\u2193 Navigate  \u00b7  Enter Execute  \u00b7  Esc Close",
            self,
        )
        hint_lbl.setObjectName("MutedLabel")
        foot.addWidget(hint_lbl)
        root.addLayout(foot)

        self._search_edit.textChanged.connect(self._apply_filter)
        self._list_widget.itemActivated.connect(self.execute_item)
        self._list_widget.itemClicked.connect(self.execute_item)
        self._search_edit.installEventFilter(self)

        self._apply_filter("")
        self._search_edit.setFocus()

    @property
    def active_category(self) -> str:
        return self._active_category

    def set_active_category(self, category: str) -> None:
        if category not in self._category_buttons:
            category = "All"
        self._active_category = category
        for cat, btn in self._category_buttons.items():
            with QtCore.QSignalBlocker(btn):
                btn.setChecked(cat == category)
        self._apply_filter(self._search_edit.text())
        self._search_edit.setFocus()

    @property
    def search_edit(self) -> QtWidgets.QLineEdit:
        return self._search_edit

    @property
    def list_widget(self) -> QtWidgets.QListWidget:
        return self._list_widget

    @property
    def executed_command_id(self) -> str | None:
        return self._executed_command_id

    def visible_command_ids(self) -> tuple[str, ...]:
        return tuple(cmd.command_id for cmd in self._filtered)

    def _apply_filter(self, query: str) -> None:
        scored: list[tuple[int, int, CommandPaletteItem]] = []
        for idx, cmd in enumerate(self._all_commands):
            if self._active_category != "All" and cmd.category != self._active_category:
                continue
            score = _fuzzy_score_command(query, cmd)
            if score is not None:
                enabled_boost = 50 if cmd.enabled else 0
                scored.append((score + enabled_boost, -idx, cmd))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        self._filtered = [t[2] for t in scored]

        self._list_widget.clear()
        if not self._filtered:
            empty_item = QtWidgets.QListWidgetItem("No matching studio commands")
            empty_item.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
            empty_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            empty_item.setForeground(QtGui.QBrush(QtGui.QColor("#64748B")))
            self._list_widget.addItem(empty_item)
            self._count_lbl.setText("0 commands")
            return

        for cmd in self._filtered:
            li = QtWidgets.QListWidgetItem(cmd.title)
            li.setData(int(QtCore.Qt.ItemDataRole.UserRole), cmd)
            if not cmd.enabled:
                li.setFlags(li.flags() & ~QtCore.Qt.ItemFlag.ItemIsEnabled)
            self._list_widget.addItem(li)

        # Select first enabled row cleanly
        for r, cmd in enumerate(self._filtered):
            if cmd.enabled:
                self._list_widget.setCurrentRow(r)
                break

        cat_note = "" if self._active_category == "All" else f" in {self._active_category}"
        self._count_lbl.setText(f"{len(self._filtered)} command(s){cat_note}")

    def execute_item(self, item: QtWidgets.QListWidgetItem | None) -> bool:
        """Execute a specific clicked/activated command row once (ignores disabled rows)."""
        if self._executed_command_id is not None or item is None:
            return False
        if not bool(item.flags() & QtCore.Qt.ItemFlag.ItemIsEnabled):
            return False
        cmd = item.data(int(QtCore.Qt.ItemDataRole.UserRole))
        if not isinstance(cmd, CommandPaletteItem) or not cmd.enabled:
            return False
        self._executed_command_id = cmd.command_id
        self.accept()
        cmd.callback()
        return True

    def execute_selected(self) -> bool:
        if self._executed_command_id is not None:
            return False
        row = self._list_widget.currentRow()
        if not (0 <= row < self._list_widget.count()):
            return False
        return self.execute_item(self._list_widget.item(row))

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if (
            watched is self._search_edit
            and event.type() == QtCore.QEvent.Type.KeyPress
            and isinstance(event, QtGui.QKeyEvent)
        ):
            key = event.key()
            if (
                key in (QtCore.Qt.Key.Key_Tab, QtCore.Qt.Key.Key_Backtab)
                and len(self._categories) > 1
            ):
                cur_idx = (
                    self._categories.index(self._active_category)
                    if self._active_category in self._categories
                    else 0
                )
                step = (
                    -1
                    if (
                        key == QtCore.Qt.Key.Key_Backtab
                        or bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
                    )
                    else 1
                )
                nxt_cat = self._categories[(cur_idx + step) % len(self._categories)]
                self.set_active_category(nxt_cat)
                return True
            if key == QtCore.Qt.Key.Key_Down:
                if self._filtered:
                    cur = self._list_widget.currentRow()
                    for nxt in range(cur + 1, min(len(self._filtered), self._list_widget.count())):
                        if self._filtered[nxt].enabled:
                            self._list_widget.setCurrentRow(nxt)
                            break
                return True
            if key == QtCore.Qt.Key.Key_Up:
                if self._filtered:
                    cur = self._list_widget.currentRow()
                    for prev in range(min(cur - 1, len(self._filtered) - 1), -1, -1):
                        if self._filtered[prev].enabled:
                            self._list_widget.setCurrentRow(prev)
                            break
                return True
            if key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                self.execute_selected()
                return True
            if key == QtCore.Qt.Key.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(watched, event)


# ---------------------------------------------------------------------------
# 9. StudioComboBox — Cross-Platform Reliable Dropdown Selector
# ---------------------------------------------------------------------------


class StudioComboBox(QtWidgets.QComboBox):
    """Studio-grade dropdown selector with guaranteed collapse and crisp UX.

    Fixes Qt6 Wayland/WSLg and Fusion popup quirks while upgrading everyday UX:
    - Always collapses immediately after any user selection (including re-selecting
      the already-active item, keyboard Enter/Escape, or Wayland compositor clicks),
      and returns keyboard focus cleanly so transport shortcuts (e.g. ``Space``)
      remain active immediately.
    - Clicking an already-open combo button cleanly collapses the popup instead of
      re-opening it.
    - Auto-expands popup width to display full untruncated item labels even when
      the host toolbar/dock combo box is compact.
    - Ignores accidental mouse-wheel scrolling while closed so hovering over docks
      or dialogs never inadvertently changes keys, audio devices, or models.
    - Paints an antialiased vector chevron that highlights and flips when open.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._popup_open = False
        self._popup_just_closed_at = 0.0
        self._hovered = False
        self._alive = True
        self._committing_selection = False
        self._activated_in_current_popup = False
        self._watched_popup_win: QtWidgets.QWidget | None = None
        self.destroyed.connect(self._mark_destroyed)

        self.setMaxVisibleItems(12)
        self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

        popup_view = QtWidgets.QListView(self)
        popup_view.setMouseTracking(True)
        popup_view.setUniformItemSizes(True)
        popup_view.setTextElideMode(QtCore.Qt.TextElideMode.ElideRight)
        popup_view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        popup_view.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        popup_view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        popup_view.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        popup_view.setSpacing(1)
        self.setView(popup_view)

        self.activated.connect(self._on_item_activated)
        popup_view.clicked.connect(self._on_view_clicked)
        popup_view.installEventFilter(self)
        popup_view.viewport().installEventFilter(self)

    def _mark_destroyed(self, _obj: object = None) -> None:
        self._alive = False

    @property
    def is_popup_open(self) -> bool:
        """Whether the dropdown popup list is currently open."""
        if not self._popup_open:
            return False
        view = self.view()
        popup_win = view.window()
        if popup_win is not None and popup_win is not self.window():
            return bool(popup_win.isVisible())
        return bool(view.isVisible())

    def _compute_popup_width(self) -> int:
        fm = self.fontMetrics()
        max_text_w = 0
        for idx in range(self.count()):
            text = self.itemText(idx)
            if text:
                max_text_w = max(max_text_w, int(fm.horizontalAdvance(text)))
        scrollbar_pad = 64 if self.count() > self.maxVisibleItems() else 44
        needed = max(int(self.width()), max_text_w + scrollbar_pad)
        max_cap = 580
        scr = self.screen()
        if scr is not None:
            avail_w = int(scr.availableGeometry().width())
            if avail_w > 120:
                max_cap = min(max_cap, avail_w - 32)
        return min(needed, max(int(self.width()), max_cap))

    def showPopup(self) -> None:
        if not self.isEnabled() or self.count() == 0:
            return
        if self._popup_open:
            self.hidePopup()
            return
        view = self.view()
        if view is not None:
            popup_w = self._compute_popup_width()
            view.setMinimumWidth(popup_w)
            popup_win = view.window()
            if popup_win is not None and popup_win is not self.window():
                popup_win.setMinimumWidth(popup_w)
                if self._watched_popup_win is not popup_win:
                    popup_win.installEventFilter(self)
                    self._watched_popup_win = popup_win
        self._popup_open = True
        self._activated_in_current_popup = False
        super().showPopup()
        self.update()

    def hidePopup(self) -> None:
        if self._popup_open:
            self._popup_just_closed_at = time.monotonic()
        self._popup_open = False
        super().hidePopup()
        view = self.view()
        if view is not None:
            popup_win = view.window()
            if popup_win is not None and popup_win is not self.window() and popup_win.isVisible():
                popup_win.hide()
        self.update()

    def _ensure_popup_closed(self) -> None:
        if not self._alive or self._popup_open:
            return
        view = self.view()
        popup_win = view.window()
        if popup_win is not None and popup_win is not self.window() and popup_win.isVisible():
            popup_win.hide()

    def _collapse_after_selection(self) -> None:
        was_open = self._popup_open
        self.hidePopup()
        if (was_open or self.hasFocus()) and not isinstance(self.window(), QtWidgets.QDialog):
            self.clearFocus()
        QtCore.QTimer.singleShot(0, self._ensure_popup_closed)

    def _commit_row_selection(self, row: int) -> None:
        if self._activated_in_current_popup:
            self._collapse_after_selection()
            return
        if not (0 <= row < self.count()):
            self._collapse_after_selection()
            return
        # Snapshot label before closing or emitting so slots mutating the combo never corrupt it.
        item_text = self.itemText(row)
        self._activated_in_current_popup = True
        self._collapse_after_selection()
        self._committing_selection = True
        try:
            if row != self.currentIndex():
                self.setCurrentIndex(row)
            self.activated.emit(row)
            self.textActivated.emit(item_text)
        finally:
            self._committing_selection = False

    def _on_item_activated(self, _index: int) -> None:
        self._activated_in_current_popup = True
        if not self._committing_selection:
            self._collapse_after_selection()

    def _on_view_clicked(self, index: QtCore.QModelIndex) -> None:
        if not index.isValid():
            return
        if not bool(index.flags() & QtCore.Qt.ItemFlag.ItemIsEnabled):
            return
        if self._activated_in_current_popup:
            self._collapse_after_selection()
            return
        self._commit_row_selection(int(index.row()))

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self._popup_open:
                self.hidePopup()
                event.accept()
                return
            if (time.monotonic() - self._popup_just_closed_at) < 0.18:
                event.accept()
                return
        super().mousePressEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if not self._popup_open:
            event.ignore()
            return
        super().wheelEvent(event)

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        etype = event.type()
        if (
            self._watched_popup_win is not None
            and watched is self._watched_popup_win
            and etype in (QtCore.QEvent.Type.Hide, QtCore.QEvent.Type.Close)
        ):
            if self._popup_open:
                self._popup_just_closed_at = time.monotonic()
                self._popup_open = False
                self.update()
            return False
        view = self.view()
        if view is not None:
            if (
                watched is view
                and etype in (QtCore.QEvent.Type.Hide, QtCore.QEvent.Type.Close)
                and self._popup_open
            ):
                self._popup_just_closed_at = time.monotonic()
                self._popup_open = False
                self.update()
                return False
            if (
                watched is view.viewport()
                and etype == QtCore.QEvent.Type.MouseButtonRelease
                and isinstance(event, QtGui.QMouseEvent)
                and event.button() == QtCore.Qt.MouseButton.LeftButton
            ):
                if self._activated_in_current_popup:
                    if self._popup_open:
                        self._collapse_after_selection()
                    return True
                pos = event.position().toPoint()
                idx = view.indexAt(pos)
                if idx.isValid() and bool(idx.flags() & QtCore.Qt.ItemFlag.ItemIsEnabled):
                    self._commit_row_selection(int(idx.row()))
                    return True
            if (
                watched is view
                and etype == QtCore.QEvent.Type.KeyPress
                and isinstance(event, QtGui.QKeyEvent)
            ):
                key = event.key()
                if key == QtCore.Qt.Key.Key_Escape:
                    self._collapse_after_selection()
                    return True
                if key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                    if self._activated_in_current_popup:
                        if self._popup_open:
                            self._collapse_after_selection()
                        return True
                    cur = view.currentIndex()
                    if cur.isValid() and bool(cur.flags() & QtCore.Qt.ItemFlag.ItemIsEnabled):
                        self._commit_row_selection(int(cur.row()))
                        return True
        return super().eventFilter(watched, event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            if not self.isEnabled():
                color = QtGui.QColor("#475569")
            elif self._popup_open:
                color = QtGui.QColor("#38BDF8")
            elif self._hovered or self.hasFocus():
                color = QtGui.QColor("#CBD5E1")
            else:
                color = QtGui.QColor("#7D8FA9")
            pen = QtGui.QPen(color, 1.55)
            pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)

            cx = float(self.width()) - 11.0
            cy = float(self.height()) * 0.5
            half_w = 3.4
            half_h = 1.8
            path = QtGui.QPainterPath()
            if self._popup_open:
                path.moveTo(cx - half_w, cy + half_h)
                path.lineTo(cx, cy - half_h)
                path.lineTo(cx + half_w, cy + half_h)
            else:
                path.moveTo(cx - half_w, cy - half_h)
                path.lineTo(cx, cy + half_h)
                path.lineTo(cx + half_w, cy - half_h)
            painter.drawPath(path)
        finally:
            painter.end()


__all__ = [
    "CAMELOT_SECTOR_HEX",
    "BipolarDbSlider",
    "CamelotBadgeDelegate",
    "CamelotWheelWidget",
    "CommandPaletteItem",
    "IsolatorCurveWidget",
    "StereoLevelMeterWidget",
    "StudioComboBox",
    "StudioCommandPaletteDialog",
    "StudioToastOverlay",
    "TapTempoTracker",
    "TimelineMinimapBar",
    "camelot_sector_color",
]
