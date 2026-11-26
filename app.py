from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from packaging.version import Version

from utils.daily_forecasting import WEATHER_COLUMNS as DAILY_WEATHER_COLUMNS
from utils.daily_forecasting import forecast_daily
from utils.reference_state import latest_actual_date, invalidate
from utils import neuralgrid as ng
from utils.forecasting import (
    forecast_recursive,
    load_bundle,
    read_demand_csv,
    resample_for_frequency,
)

# Streamlit version compatibility: newer versions use width="stretch",
# older ones use use_container_width=True. Use as: st.plotly_chart(fig, **STRETCH)
_STREAMLIT_NEW = Version(st.__version__.split("+")[0]) >= Version("1.50")

STRETCH = (
    {"width": "stretch"} if _STREAMLIT_NEW else {"use_container_width": True}
)


# Display tables without importing PyArrow (blocked by Windows on this PC).
def render_dataframe(data, *, hide_index=False, column_config=None, **_kwargs):
    frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    formatters = {}
    date_formats = {"DD MMM YYYY": "%d %b %Y", "ddd, DD MMM YYYY": "%a, %d %b %Y"}
    for column, config in (column_config or {}).items():
        if column not in frame.columns or not isinstance(config, dict):
            continue
        settings = config.get("type_config", {})
        fmt = settings.get("format")
        if settings.get("type") in ("date", "datetime"):
            date_fmt = date_formats.get(fmt, "%d %b %Y")
            frame[column] = pd.to_datetime(frame[column], errors="coerce").dt.strftime(date_fmt)
        elif isinstance(fmt, str) and "%" in fmt:
            formatters[column] = lambda value, pattern=fmt: (
                "" if pd.isna(value) else pattern % value
            )
    table = frame.to_html(
        index=not hide_index,
        escape=True,
        na_rep="",
        border=0,
        formatters=formatters,
        classes="ng-safe-table",
    )
    st.markdown(
        "<style>"
        ".ng-table-scroll{max-height:420px;overflow:auto;width:100%;"
        "border:1px solid rgba(128,128,128,.25);border-radius:10px;}"
        ".ng-safe-table{width:100%;border-collapse:collapse;font-size:14px;}"
        ".ng-safe-table th,.ng-safe-table td{padding:9px 12px;"
        "border-bottom:1px solid rgba(128,128,128,.18);text-align:left;white-space:nowrap;}"
        ".ng-safe-table thead th{position:sticky;top:0;background:#142033;color:#edf2fa;}"
        "</style><div class=\"ng-table-scroll\">" + table.replace("\n", "") + "</div>",
        unsafe_allow_html=True,
    )


# ============================================================================
# 1. PATHS AND CONSTANTS
# ============================================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

INTEGRATED_FILE = DATA_DIR / "DelhiGridAI_Integrated_Daily_Dataset_Detailed.csv"
DAILY_WEATHER_FILE = DATA_DIR / "DelhiGridAI_Weather_Daily_History.csv"
FESTIVAL_CSV = DATA_DIR / "festival_calendar.csv"
FIVE_MINUTE_PATTERN = "powerdemand_5min*.csv"

DAILY_PEAK_MODEL = MODEL_DIR / "NeuralGrid_daily_peak_weather_xgb.json"
DAILY_ENERGY_MODEL = MODEL_DIR / "NeuralGrid_daily_energy_weather_xgb.json"
CURVE_5MIN_MODEL = MODEL_DIR / "delhigrid_5min_bundle.joblib"
CURVE_HOURLY_MODEL = MODEL_DIR / "delhigrid_hourly_bundle.joblib"

ASSET_CHECKS = [
    ("Daily peak model", DAILY_PEAK_MODEL),
    ("Daily energy model", DAILY_ENERGY_MODEL),
    ("5-minute model", CURVE_5MIN_MODEL),
    ("Hourly model", CURVE_HOURLY_MODEL),
]

# Festival dates. Lunar festivals move every year, so they are listed per year.
# Dates for 2026-2027 were checked against published calendars; 2021-2025 are
# standard published dates. Verify against an official panchang before relying
# on them, or override/extend them with data/festival_calendar.csv.
LUNAR_FESTIVALS = {
    "Holi": {
        "category": "Hindu",
        "dates": [
            "2021-03-29", "2022-03-18", "2023-03-08", "2024-03-25",
            "2025-03-14", "2026-03-04", "2027-03-22",
        ],
    },
    "Eid al-Fitr": {
        "category": "Muslim",
        "dates": [
            "2021-05-14", "2022-05-03", "2023-04-22", "2024-04-11",
            "2025-03-31", "2026-03-21", "2027-03-10",
        ],
    },
    "Raksha Bandhan": {
        "category": "Hindu",
        "dates": [
            "2021-08-22", "2022-08-11", "2023-08-30", "2024-08-19",
            "2025-08-09", "2026-08-28", "2027-08-17",
        ],
    },
    "Dussehra": {
        "category": "Hindu",
        "dates": [
            "2021-10-15", "2022-10-05", "2023-10-24", "2024-10-12",
            "2025-10-02", "2026-10-20", "2027-10-09",
        ],
    },
    "Diwali": {
        "category": "Hindu",
        "dates": [
            "2021-11-04", "2022-10-24", "2023-11-12", "2024-11-01",
            "2025-10-20", "2026-11-08", "2027-10-29",
        ],
    },
    "Chhath Puja": {
        "category": "Hindu",
        "dates": [
            "2021-11-10", "2022-10-30", "2023-11-19", "2024-11-07",
            "2025-10-27", "2026-11-15", "2027-11-04",
        ],
    },
}

FIXED_FESTIVALS = {
    "Lohri": (1, 13),
    "Republic Day": (1, 26),
    "Independence Day": (8, 15),
    "Gandhi Jayanti": (10, 2),
    "Christmas": (12, 25),
}

CALENDAR_YEARS = range(2021, 2028)

# Design tokens (used by charts and cards)
AMBER = "#F5A524"
ORANGE = "#FF7A1A"
SKY = "#38BDF8"
GREEN = "#34D399"
YELLOW = "#FBBF24"
RED = "#F87171"
VIOLET = "#A78BFA"
GRID = "#1A212C"

NAV_ITEMS = {
    "Overview": "◉",
    "Forecast Lab": "⚡",
    "Festival Calendar": "✦",
    "Weather Impact": "≋",
}

PAGE_SUBTITLES = {
    "Forecast Lab": "Generate daily and short-term demand forecasts.",
    "Festival Calendar": "Plan for festival-day demand using forecasts and measured historical effects.",
    "Weather Impact": "How demand changes with temperature, wind and other weather factors.",
}


# ============================================================================
# 2. STREAMLIT PAGE AND VISUAL THEME
# ============================================================================

st.set_page_config(
    page_title="NeuralGrid | Demand Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Opening sequence (cinematic lightning intro)
#
# st.markdown() cannot run JavaScript, and a components iframe cannot cover the
# dashboard. So the sequence works in three parts:
#   1. a CSS-only navy "cover" (st.markdown) hides the dashboard instantly,
#      with a pure-CSS timeout in case nothing else loads;
#   2. a zero-height components.html iframe injects the animation script into
#      the PARENT page (same origin), where it builds a full-screen <canvas>
#      overlay and keeps running even after Streamlit removes the iframe;
#   3. the script plays ~4 s, splits the screen along a jagged seam, removes
#      its own overlay, listeners and timers, and hides the cover.
# It plays once per browser tab session (sessionStorage); the sidebar button
# replays it on demand. Nothing here blocks Python.
# ----------------------------------------------------------------------------

NG_INTRO_JS = r"""
/* NeuralGrid cinematic opening sequence.
 * Runs in the PARENT (Streamlit) window so it can cover the whole dashboard and
 * keeps running even after the tiny bootstrap iframe is removed by a rerun.
 * Everything is drawn on one canvas: no external assets, no libraries.
 */
(function (OPTS) {
  "use strict";

  var W = window, D = document;
  var OVERLAY_ID = "ng-intro-overlay";
  var STORE_KEY = "ng_intro_played_v2";
  var COVER_HIDE_ID = "ng-intro-cover-hide";

  /* Hide the CSS cover with a stylesheet of our own. Never write inline styles on
   * Streamlit-rendered nodes: React reuses DOM nodes between reruns and would keep them. */
  function hideCoverNow() {
    if (D.getElementById(COVER_HIDE_ID)) return;
    var st = D.createElement("style");
    st.id = COVER_HIDE_ID;
    st.textContent = ".ng-intro-cover{display:none !important;}";
    D.head.appendChild(st);
  }

  /* ---------- timeline (milliseconds) ---------- */
  var T_LEADER = 1000;      // jagged strokes start
  var T_IMPACT = 1200;      // bolt snaps in, shockwave, sparks
  var T_BRAND = 1650;       // lettering starts
  var T_SWEEP0 = 2050, T_SWEEP1 = 2560;
  var T_SUB = 2350;
  var T_SPLIT = 3150;       // seam strike
  var T_OPEN = 3300;        // halves start retracting
  var T_END = 3950;         // everything finished
  var MAX_APP_WAIT = 2500;  // hold on the brand if the dashboard is still computing
  var HARD_TIMEOUT = T_END + MAX_APP_WAIT + 2500;

  var CYAN = [56, 214, 255], AMBER = [255, 178, 46], GOLD = [255, 194, 74], WHITE = [255, 255, 255];

  /* ---------- tiny helpers ---------- */
  function rgba(c, a) { return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + Math.max(0, Math.min(1, a)) + ")"; }
  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
  function sat(v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function easeOutCubic(t) { t = sat(t); return 1 - Math.pow(1 - t, 3); }
  function easeInCubic(t) { t = sat(t); return t * t * t; }
  function easeInOutQuart(t) { t = sat(t); return t < 0.5 ? 8 * t * t * t * t : 1 - Math.pow(-2 * t + 2, 4) / 2; }
  function elasticOut(t) {
    t = sat(t);
    if (t === 0 || t === 1) return t;
    return Math.pow(2, -10 * t) * Math.sin((t * 10 - 0.75) * (2 * Math.PI / 3)) + 1;
  }
  function rng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* jagged polyline between two points */
  function jag(x0, y0, x1, y1, seg, amp, rnd) {
    var pts = [[x0, y0]], dx = x1 - x0, dy = y1 - y0;
    var L = Math.sqrt(dx * dx + dy * dy) || 1, nx = -dy / L, ny = dx / L;
    for (var i = 1; i < seg; i++) {
      var t = i / seg, o = (rnd() * 2 - 1) * amp;
      pts.push([x0 + dx * t + nx * o, y0 + dy * t + ny * o]);
    }
    pts.push([x1, y1]);
    return pts;
  }
  /* add path for the first `frac` of a polyline's length */
  function pathPts(g, pts, frac) {
    if (frac <= 0 || pts.length < 2) return;
    var i, total = 0, segL = [];
    for (i = 1; i < pts.length; i++) {
      var l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
      segL.push(l); total += l;
    }
    var lim = total * Math.min(1, frac), acc = 0;
    g.moveTo(pts[0][0], pts[0][1]);
    for (i = 1; i < pts.length; i++) {
      var sl = segL[i - 1];
      if (acc + sl <= lim) { g.lineTo(pts[i][0], pts[i][1]); acc += sl; }
      else {
        var k = sl > 0 ? (lim - acc) / sl : 0;
        g.lineTo(pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * k, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * k);
        break;
      }
    }
  }
  /* layered electric stroke: wide cyan glow -> narrow white core */
  function bolt3(g, pts, frac, w, alpha, tint) {
    tint = tint || CYAN;
    g.save();
    g.lineCap = "round"; g.lineJoin = "round";
    g.globalCompositeOperation = "lighter";
    var layers = [[w * 6, 0.07, tint], [w * 2.6, 0.2, tint], [w * 1.2, 0.55, WHITE]];
    for (var i = 0; i < layers.length; i++) {
      g.beginPath(); pathPts(g, pts, frac);
      g.strokeStyle = rgba(layers[i][2], layers[i][1] * alpha);
      g.lineWidth = layers[i][0];
      g.stroke();
    }
    g.globalCompositeOperation = "source-over";
    g.beginPath(); pathPts(g, pts, frac);
    g.strokeStyle = rgba(WHITE, 0.95 * alpha); g.lineWidth = Math.max(0.8, w * 0.55);
    g.stroke();
    g.restore();
  }

  /* classic bolt silhouette in unit space (height 1, centred on 0,0) */
  var BOLT = [[-0.04, -0.50], [0.20, -0.50], [0.06, -0.12], [0.24, -0.12], [-0.16, 0.50], [-0.05, 0.04], [-0.24, 0.04]];

  /* ======================================================================== */

  function start() {
    var prev = W.__ngIntro;
    if (prev && prev.destroy) { try { prev.destroy(); } catch (e) { /* ignore */ } }

    var reduced = false;
    try { reduced = !!(W.matchMedia && W.matchMedia("(prefers-reduced-motion: reduce)").matches); } catch (e) { /* ignore */ }

    showCover();
    var alive = true, raf = 0, hardTimer = 0, initTimer = 0, endTimer = 0;
    var overlay, canvas, ctx, sc, sg, tc, tg;
    var vw = 0, vh = 0, dpr = 1;
    var L = {};            // layout
    var built = {};        // generated geometry
    var tl = 0, tr = 0, last = 0, started = 0;
    var released = false, holdMs = 0, firstFrame = false, skipRequested = false;

    function hideCover() { hideCoverNow(); }
    function showCover() { var st = D.getElementById(COVER_HIDE_ID); if (st && st.parentNode) st.parentNode.removeChild(st); }

    function cleanup() {
      if (!alive) return;
      alive = false;
      if (raf) W.cancelAnimationFrame(raf);
      clearTimeout(hardTimer); clearTimeout(initTimer); clearTimeout(endTimer);
      W.removeEventListener("resize", onResize);
      W.removeEventListener("orientationchange", onResize);
      D.removeEventListener("keydown", onKey, true);
      if (overlay) {
        overlay.removeEventListener("pointerdown", onSkip);
        if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
      }
      hideCover();
      canvas = ctx = sc = sg = tc = tg = null;
      if (W.__ngIntro && W.__ngIntro.token === token) { try { delete W.__ngIntro; } catch (e) { W.__ngIntro = undefined; } }
      var self = D.getElementById("ng-intro-script");
      if (self && self.parentNode) self.parentNode.removeChild(self);
    }
    var token = {};
    W.__ngIntro = { token: token, destroy: cleanup };

    /* ---------- layout ---------- */
    function layout() {
      vw = Math.max(280, W.innerWidth || D.documentElement.clientWidth);
      vh = Math.max(320, W.innerHeight || D.documentElement.clientHeight);
      var raw = W.devicePixelRatio || 1;
      dpr = Math.max(1, Math.min(raw, 2, Math.sqrt(3.4e6 / (vw * vh))));
      var cw = Math.round(vw * dpr), ch = Math.round(vh * dpr);
      canvas.width = cw; canvas.height = ch; sc.width = cw; sc.height = ch;

      var B = clamp(Math.min(vh * 0.34, vw * 0.58), 110, 340);
      var fs = clamp(Math.min(vw * 0.13, vh * 0.1, 88), 30, 88);
      var font = "800 " + fs + "px Inter, 'Segoe UI', system-ui, -apple-system, sans-serif";
      var tg0 = sg; tg0.font = font;
      var word = "NeuralGrid", track = fs * 0.03, xs = [], tw = 0, i, ws = [];
      for (i = 0; i < word.length; i++) { ws.push(tg0.measureText(word[i]).width); }
      for (i = 0; i < word.length; i++) { xs.push(tw); tw += ws[i] + track; }
      tw -= track;
      var maxW = vw * 0.88;
      if (tw > maxW) { var k = maxW / tw; fs = Math.floor(fs * k); font = "800 " + fs + "px Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"; tg0.font = font; tw = 0; xs = []; ws = []; track = fs * 0.03; for (i = 0; i < word.length; i++) { ws.push(tg0.measureText(word[i]).width); } for (i = 0; i < word.length; i++) { xs.push(tw); tw += ws[i] + track; } tw -= track; }

      var sub = clamp(fs * 0.22, 11, 18), subTxt = "DELHI ELECTRICITY DEMAND FORECASTING";
      var subTrack = sub * 0.2, subFont = "600 " + sub + "px Inter, 'Segoe UI', system-ui, sans-serif";
      sg.font = subFont;
      var sws = [], stw = 0;
      for (i = 0; i < subTxt.length; i++) { sws.push(sg.measureText(subTxt[i]).width); stw += sws[i] + subTrack; }
      stw -= subTrack;
      while (stw > vw * 0.92 && sub > 8) {
        sub -= 0.5; subTrack = sub * 0.16; subFont = "600 " + sub + "px Inter, 'Segoe UI', system-ui, sans-serif"; sg.font = subFont;
        sws = []; stw = 0;
        for (i = 0; i < subTxt.length; i++) { sws.push(sg.measureText(subTxt[i]).width); stw += sws[i] + subTrack; }
        stw -= subTrack;
      }

      var gap1 = fs * 0.28, gap2 = fs * 0.5;
      var groupH = B + gap1 + fs * 0.86 + gap2 + sub;
      var top = Math.max(vh * 0.04, (vh - groupH) / 2);
      var cx = vw / 2, cy = top + B / 2;
      var brandBase = top + B + gap1 + fs * 0.82;
      var subY = brandBase + gap2 * 0.62 + sub;

      L = {
        B: B, fs: fs, font: font, word: word, xs: xs, tw: tw, ws: ws, track: track,
        sub: sub, subTxt: subTxt, subFont: subFont, sws: sws, stw: stw, subTrack: subTrack,
        cx: cx, cy: cy, brandBase: brandBase, subY: subY, top: top,
        shake: Math.min(9, vw * 0.011), speed: Math.max(vw, vh) * 0.00085, diag: Math.sqrt(vw * vw + vh * vh)
      };

      // text offscreen
      var pad = fs * 0.5;
      tc.width = Math.ceil((tw + pad * 2) * dpr); tc.height = Math.ceil(fs * 1.5 * dpr);
      L.tcw = tc.width / dpr; L.tch = tc.height / dpr; L.pad = pad;

      // static gradients
      var bg = sg.createRadialGradient(cx, cy, 0, cx, cy, L.diag * 0.62);
      bg.addColorStop(0, "#0C2140"); bg.addColorStop(0.45, "#071428"); bg.addColorStop(1, "#040913");
      L.bg = bg;
      var vg = sg.createRadialGradient(cx, vh * 0.5, Math.min(vw, vh) * 0.35, cx, vh * 0.5, L.diag * 0.62);
      vg.addColorStop(0, "rgba(2,5,12,0)"); vg.addColorStop(1, "rgba(2,5,12,0.62)");
      L.vg = vg;
      var gf = sg.createLinearGradient(0, cy, 0, vh); gf.addColorStop(0, rgba(CYAN, 0)); gf.addColorStop(0.25, rgba(CYAN, 0.1)); gf.addColorStop(1, rgba(CYAN, 0.42));
      var gc = sg.createLinearGradient(0, cy, 0, 0); gc.addColorStop(0, rgba(CYAN, 0)); gc.addColorStop(0.25, rgba(CYAN, 0.1)); gc.addColorStop(1, rgba(CYAN, 0.42));
      L.gridF = gf; L.gridC = gc;

      buildGeometry();
    }

    /* ---------- generated geometry (deterministic) ---------- */
    function buildGeometry() {
      var r = rng(20260711), i, j;
      var small = vw < 700;
      var NP = small ? 70 : 130;
      var NS = small ? 52 : 92;
      var NT = small ? 8 : 12;
      var B = L.B, cx = L.cx, cy = L.cy;

      // particles
      var parts = [];
      for (i = 0; i < NP; i++) {
        var delay = r() * 520;
        parts.push({
          a0: r() * Math.PI * 2, R0: L.diag * (0.28 + r() * 0.34), delay: delay,
          dur: 520 + r() * (T_LEADER - 40 - delay - 520 > 120 ? Math.min(380, T_LEADER - 40 - delay - 520) : 120),
          swirl: (r() < 0.5 ? -1 : 1) * (1.1 + r() * 1.9), size: 0.8 + r() * 1.6, c: r() < 0.58 ? CYAN : AMBER
        });
      }
      // particle-to-particle arcs
      var pairs = [];
      for (i = 0; i < (small ? 7 : 12); i++) pairs.push({ a: (r() * NP) | 0, b: (r() * NP) | 0, ph: r() });

      // long conduction strokes feeding the bolt
      var feeds = [], rr = rng(77);
      for (i = 0; i < 5; i++) {
        var ang = -Math.PI / 2 + (i - 2) * 0.62 + (rr() - 0.5) * 0.3;
        var sx = cx + Math.cos(ang) * L.diag * 0.5, sy = cy + Math.sin(ang) * L.diag * 0.5;
        feeds.push(jag(sx, sy, cx + (rr() - 0.5) * B * 0.2, cy + (rr() - 0.5) * B * 0.2, 14, B * 0.09, rr));
      }
      // leader along the bolt spine, with branches
      var rl = rng(4242);
      var top = [cx + B * 0.08, cy - B * 0.5], bot = [cx - B * 0.16, cy + B * 0.5];
      var leader = jag(top[0], top[1], bot[0], bot[1], 11, B * 0.055, rl);
      var branches = [];
      for (i = 0; i < 5; i++) {
        var idx = 2 + ((rl() * (leader.length - 4)) | 0), p0 = leader[idx];
        var dir = (rl() < 0.5 ? -1 : 1) * (0.55 + rl() * 0.7) + Math.PI / 2;
        var len = B * (0.16 + rl() * 0.24);
        var b1 = jag(p0[0], p0[1], p0[0] + Math.cos(dir) * len, p0[1] + Math.sin(dir) * len, 5, B * 0.03, rl);
        branches.push(b1);
        if (rl() < 0.6) { var q = b1[3]; var d2 = dir + (rl() - 0.5) * 1.4; branches.push(jag(q[0], q[1], q[0] + Math.cos(d2) * len * 0.5, q[1] + Math.sin(d2) * len * 0.5, 3, B * 0.02, rl)); }
      }
      // arcs around the bolt (anchored to bolt surface)
      var arcs = [];
      for (i = 0; i < (small ? 5 : 8); i++) {
        var pi0 = (rl() * BOLT.length) | 0, pa = BOLT[pi0], pb = BOLT[(pi0 + 1) % BOLT.length], tt = rl();
        var ax = lerp(pa[0], pb[0], tt), ay = lerp(pa[1], pb[1], tt);
        var outA = Math.atan2(ay, ax) + (rl() - 0.5) * 1.1;
        arcs.push({ ax: ax, ay: ay, ang: outA, len: 0.2 + rl() * 0.32, ph: rl(), seed: (rl() * 1e6) | 0 });
      }

      // circuit network
      var traces = [], rc = rng(9001), seg = Math.max(vw, vh) * 0.062;
      var DIRS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
      function walk(x, y, h, n, delay0, isBranch) {
        var pts = [[x, y]], cum = [0], nodes = [], total = 0;
        for (var s = 0; s < n; s++) {
          var d = DIRS[(h + 8) % 8], norm = Math.hypot(d[0], d[1]), ln = seg * (0.6 + rc() * 1.0);
          x += d[0] / norm * ln; y += d[1] / norm * ln;
          if (x < -30 || x > vw + 30 || y < -30 || y > vh + 30) { x = clamp(x, -30, vw + 30); y = clamp(y, -30, vh + 30); pts.push([x, y]); total += ln; cum.push(total); nodes.push(pts.length - 1); break; }
          pts.push([x, y]); total += ln; cum.push(total);
          if (rc() < 0.75) nodes.push(pts.length - 1);
          var turn = rc();
          if (turn < 0.34) h += 1; else if (turn < 0.68) h -= 1; else if (turn < 0.78) h += 2; else if (turn < 0.88) h -= 2;
        }
        if (nodes.indexOf(pts.length - 1) < 0) nodes.push(pts.length - 1);
        return { pts: pts, cum: cum, total: total, nodes: nodes, delay: delay0, branch: isBranch };
      }
      for (i = 0; i < NT; i++) {
        var a = (i / NT) * Math.PI * 2 + (rc() - 0.5) * 0.35;
        var sr = B * (0.5 + rc() * 0.12);
        var sx2 = cx + Math.cos(a) * sr, sy2 = cy + Math.sin(a) * sr * 0.85;
        var h0 = Math.round(a / (Math.PI / 4));
        var tr0 = walk(sx2, sy2, h0, 8 + ((rc() * 3) | 0), rc() * 90, false);
        traces.push(tr0);
        var nb = 1 + ((rc() * 2) | 0);
        for (j = 0; j < nb; j++) {
          var vi = 1 + ((rc() * Math.max(1, tr0.pts.length - 3)) | 0);
          var vp = tr0.pts[vi];
          var hb = h0 + (rc() < 0.5 ? 2 : -2);
          var br = walk(vp[0], vp[1], hb, 4 + ((rc() * 3) | 0), tr0.delay + tr0.cum[vi] / L.speed, true);
          traces.push(br);
        }
      }

      // sparks
      var sparks = [], rs = rng(31337);
      for (i = 0; i < NS; i++) {
        var sa = rs() * Math.PI * 2, spd = 0.25 + Math.pow(rs(), 1.6) * 1.55;
        var spineT = rs() - 0.5;
        sparks.push({
          ox: cx + spineT * B * 0.22, oy: cy + spineT * B * 0.5 * 0.7, dx: Math.cos(sa), dy: Math.sin(sa), v: spd * L.speed * 1.35,
          len: 8 + rs() * 40, life: 450 + rs() * 800, w: 0.8 + rs() * 1.8, c: rs() < 0.45 ? WHITE : (rs() < 0.6 ? AMBER : CYAN), g: rs() * 0.00012
        });
      }

      // seam for the final split
      var rz = rng(555), seam = [], segs = 15, amp = Math.max(10, vw * 0.032);
      for (i = 0; i <= segs; i++) {
        var yy = -12 + (vh + 24) * (i / segs);
        seam.push([cx + (i === 0 || i === segs ? 0 : (rz() * 2 - 1) * amp), yy]);
      }
      var seamBranches = [];
      for (i = 0; i < 6; i++) {
        var si = 2 + ((rz() * (segs - 3)) | 0), sp = seam[si], sd = (rz() < 0.5 ? -1 : 1);
        seamBranches.push(jag(sp[0], sp[1], sp[0] + sd * amp * (1.2 + rz() * 2), sp[1] + (rz() - 0.2) * amp * 3, 4, amp * 0.25, rz));
      }

      built = { parts: parts, pairs: pairs, feeds: feeds, leader: leader, branches: branches, arcs: arcs, traces: traces, sparks: sparks, seam: seam, seamBranches: seamBranches, amp: amp };
    }

    /* ---------- drawing ---------- */
    function gridPath(g, side, tl_, tr_) {
      var cx = L.cx, gy = L.cy, ext = side > 0 ? vh - gy : gy, i, n = 15;
      var scroll = (tr_ * 0.00022) % 1;
      for (i = 0; i < n; i++) {
        var u = (i + scroll) / n, y = gy + side * ext * Math.pow(u, 2.1);
        g.moveTo(0, y); g.lineTo(vw, y);
      }
      var R = vw < 700 ? 6 : 10;
      for (i = -R; i <= R; i++) {
        var ex = cx + i * (vw * 0.62 / R * 1.5);
        g.moveTo(cx + i * 4, gy); g.lineTo(ex, gy + side * ext);
      }
    }
    function drawGrid(g, tl_, tr_, tau) {
      var a = easeOutCubic(tl_ / 700) * (tau > 0 ? lerp(1, 0.7, sat(tau / 900)) : 1);
      g.save();
      g.lineWidth = 1; g.globalAlpha = a;
      g.beginPath(); gridPath(g, 1, tl_, tr_); g.strokeStyle = L.gridF; g.stroke();
      g.beginPath(); gridPath(g, -1, tl_, tr_); g.strokeStyle = L.gridC; g.stroke();
      // shockwave lights the grid as it passes
      if (tau > 0 && tau < 1200) {
        var R = shockR(tau), band = L.B * 0.4;
        g.save();
        g.beginPath(); g.arc(L.cx, L.cy, R + band, 0, Math.PI * 2); g.arc(L.cx, L.cy, Math.max(0, R - band), 0, Math.PI * 2, true);
        g.clip("evenodd");
        g.globalCompositeOperation = "lighter";
        g.globalAlpha = (1 - tau / 1200) * 0.95;
        g.lineWidth = 1.6; g.strokeStyle = rgba(CYAN, 0.75);
        g.beginPath(); gridPath(g, 1, tl_, tr_); gridPath(g, -1, tl_, tr_); g.stroke();
        g.restore();
      }
      g.restore();
    }
    function shockR(tau) { return easeOutCubic(tau / 1000) * L.diag * 0.62; }

    function drawParticles(g, t) {
      var P = built.parts, cx = L.cx, cy = L.cy, i, pos = [];
      g.save(); g.globalCompositeOperation = "lighter"; g.lineCap = "round";
      for (i = 0; i < P.length; i++) {
        var p = P[i], tt = (t - p.delay) / p.dur;
        if (tt <= 0 || tt >= 1) { pos.push(null); continue; }
        var e = Math.pow(tt, 2.4), e0 = Math.pow(Math.max(0, tt - 0.09), 2.4);
        var r1 = p.R0 * (1 - e), a1 = p.a0 + p.swirl * e, r0 = p.R0 * (1 - e0), a0 = p.a0 + p.swirl * e0;
        var x1 = cx + Math.cos(a1) * r1, y1 = cy + Math.sin(a1) * r1 * 0.78, x0 = cx + Math.cos(a0) * r0, y0 = cy + Math.sin(a0) * r0 * 0.78;
        pos.push([x1, y1]);
        var al = Math.min(1, tt * 6) * (1 - Math.pow(tt, 6));
        g.strokeStyle = rgba(p.c, 0.5 * al); g.lineWidth = p.size * 1.6;
        g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
        g.fillStyle = rgba(p.c, 0.95 * al);
        g.beginPath(); g.arc(x1, y1, p.size * (1 + e * 0.8), 0, 6.283); g.fill();
        g.fillStyle = rgba(p.c, 0.18 * al);
        g.beginPath(); g.arc(x1, y1, p.size * 4, 0, 6.283); g.fill();
      }
      // brief arcs between nearby particles
      var maxd = Math.min(vw, vh) * 0.3, Pr = built.pairs;
      for (i = 0; i < Pr.length; i++) {
        var A = pos[Pr[i].a], Bp = pos[Pr[i].b];
        if (!A || !Bp || Pr[i].a === Pr[i].b) continue;
        var d = Math.hypot(A[0] - Bp[0], A[1] - Bp[1]);
        if (d > maxd || d < 8) continue;
        var env = Math.pow(Math.sin(Math.PI * (((t / 340) + Pr[i].ph) % 1)), 2) * (1 - d / maxd);
        if (env < 0.04) continue;
        var rj = rng(Math.floor(t / 70) * 131 + i * 17);
        var pts = jag(A[0], A[1], Bp[0], Bp[1], 6, d * 0.12, rj);
        g.beginPath(); pathPts(g, pts, 1); g.strokeStyle = rgba(CYAN, 0.7 * env); g.lineWidth = 1; g.stroke();
      }
      g.restore();
    }

    function drawCore(g, t) {
      if (t < 250 || t > T_IMPACT + 60) return;
      var grow = easeOutCubic((t - 250) / 700);
      var squeeze = t > 940 ? 1 - 0.62 * easeInCubic((t - 940) / 140) : 1;
      var r = L.B * 0.2 * grow * squeeze;
      if (t > T_IMPACT) r *= 1 - sat((t - T_IMPACT) / 60);
      g.save(); g.globalCompositeOperation = "lighter";
      var gr = g.createRadialGradient(L.cx, L.cy, 0, L.cx, L.cy, Math.max(1, r * 2.4));
      gr.addColorStop(0, "rgba(255,255,255,0.95)"); gr.addColorStop(0.25, rgba(CYAN, 0.55)); gr.addColorStop(1, rgba(CYAN, 0));
      g.fillStyle = gr; g.beginPath(); g.arc(L.cx, L.cy, Math.max(1, r * 2.4), 0, 6.283); g.fill();
      g.restore();
    }

    function drawLeader(g, t) {
      if (t < T_LEADER - 40) return;
      var p = easeOutCubic((t - (T_LEADER - 40)) / 240);
      var fade = t > T_IMPACT ? 1 - sat((t - T_IMPACT) / 380) : 1;
      if (fade <= 0) return;
      var w = Math.max(1.2, L.B * 0.012), i;
      for (i = 0; i < built.feeds.length; i++) {
        var fp = sat((t - (T_LEADER - 60) - i * 14) / 220);
        if (fp > 0) bolt3(g, built.feeds[i], easeOutCubic(fp), w * 0.7, 0.8 * fade, CYAN);
      }
      bolt3(g, built.leader, p, w * 1.6, fade, CYAN);
      for (i = 0; i < built.branches.length; i++) {
        var bp = sat((p - 0.18 - i * 0.07) / 0.5);
        if (bp > 0) bolt3(g, built.branches[i], bp, w, 0.9 * fade, CYAN);
      }
    }

    function boltPath(g, s) {
      g.beginPath();
      for (var i = 0; i < BOLT.length; i++) { var x = BOLT[i][0] * s, y = BOLT[i][1] * s; if (i) g.lineTo(x, y); else g.moveTo(x, y); }
      g.closePath();
    }
    function drawBolt(g, t, tr_) {
      var tau = t - T_IMPACT;
      if (tau < 0) return;
      var e = elasticOut(tau / 560);
      var sc_ = 0.55 + 0.45 * e;
      var rot = (1 - e) * -0.16;
      var breathe = 1 + 0.035 * Math.sin(tr_ / 380);
      var B = L.B;
      g.save();
      g.translate(L.cx, L.cy); g.rotate(rot); g.scale(sc_, sc_);
      g.globalAlpha = sat(tau / 40);
      g.lineJoin = "round"; g.lineCap = "round";
      // outer glow
      g.save(); g.globalCompositeOperation = "lighter";
      var gl = g.createRadialGradient(0, 0, B * 0.05, 0, 0, B * 1.05);
      gl.addColorStop(0, rgba(AMBER, 0.34 * breathe)); gl.addColorStop(0.45, rgba(CYAN, 0.12 * breathe)); gl.addColorStop(1, rgba(CYAN, 0));
      g.fillStyle = gl; g.beginPath(); g.arc(0, 0, B * 1.05, 0, 6.283); g.fill();
      var ws = [B * 0.2, B * 0.1, B * 0.05], as = [0.06, 0.1, 0.18], cs = [CYAN, AMBER, AMBER];
      for (var i = 0; i < 3; i++) { boltPath(g, B); g.lineWidth = ws[i]; g.strokeStyle = rgba(cs[i], as[i] * breathe); g.stroke(); }
      g.restore();
      // body: gold gradient, white core, golden edges
      var gb = g.createLinearGradient(0, -B * 0.5, 0, B * 0.5);
      gb.addColorStop(0, "#FFFFFF"); gb.addColorStop(0.5, "#FFF6D6"); gb.addColorStop(1, "#FFE9A8");
      boltPath(g, B); g.fillStyle = gb; g.fill();
      g.save(); boltPath(g, B); g.clip();
      var ge = g.createLinearGradient(0, -B * 0.5, 0, B * 0.5);
      ge.addColorStop(0, "#FFD36B"); ge.addColorStop(0.5, "#FFB22E"); ge.addColorStop(1, "#FF8A1F");
      g.strokeStyle = ge; g.lineWidth = B * 0.115; boltPath(g, B); g.stroke();
      g.strokeStyle = "rgba(255,255,255,0.9)"; g.lineWidth = B * 0.03; boltPath(g, B); g.stroke();
      g.restore();
      boltPath(g, B); g.strokeStyle = "#FFC24A"; g.lineWidth = Math.max(1.5, B * 0.012); g.stroke();
      g.restore();
    }

    function drawArcs(g, t, tr_) {
      var tau = t - T_IMPACT;
      if (tau < 80) return;
      var A = built.arcs, B = L.B, rampUp = sat((tau - 80) / 300);
      for (var i = 0; i < A.length; i++) {
        var a = A[i];
        var env = Math.pow(Math.sin(Math.PI * (((tr_ / 620) + a.ph) % 1)), 1.5) * rampUp;
        if (env < 0.05) continue;
        var rj = rng(a.seed + Math.floor(tr_ / 60));
        var x0 = L.cx + a.ax * B, y0 = L.cy + a.ay * B, len = a.len * B;
        var pts = jag(x0, y0, x0 + Math.cos(a.ang) * len, y0 + Math.sin(a.ang) * len, 7, B * 0.035, rj);
        bolt3(g, pts, 1, Math.max(1, B * 0.007), 0.85 * env, CYAN);
      }
    }

    function drawShock(g, tau) {
      if (tau < 0 || tau > 1100) return;
      g.save(); g.globalCompositeOperation = "lighter";
      var R = shockR(tau), k = 1 - tau / 1100, B = L.B;
      // soft body
      var gr = g.createRadialGradient(L.cx, L.cy, Math.max(0, R - B * 0.5), L.cx, L.cy, R + B * 0.12);
      gr.addColorStop(0, rgba(CYAN, 0)); gr.addColorStop(0.85, rgba(CYAN, 0.14 * k)); gr.addColorStop(1, rgba(CYAN, 0));
      g.fillStyle = gr; g.beginPath(); g.arc(L.cx, L.cy, R + B * 0.12, 0, 6.283); g.fill();
      g.lineWidth = Math.max(1, B * 0.05 * k); g.strokeStyle = rgba(WHITE, 0.6 * k * k);
      g.beginPath(); g.arc(L.cx, L.cy, R, 0, 6.283); g.stroke();
      g.lineWidth = Math.max(1, B * 0.02 * k); g.strokeStyle = rgba(CYAN, 0.8 * k);
      g.beginPath(); g.arc(L.cx, L.cy, R * 0.985, 0, 6.283); g.stroke();
      var tau2 = tau - 110;
      if (tau2 > 0) {
        var R2 = shockR(tau2 * 0.9), k2 = 1 - tau2 / 1100;
        if (k2 > 0) { g.lineWidth = Math.max(1, B * 0.02 * k2); g.strokeStyle = rgba(AMBER, 0.7 * k2); g.beginPath(); g.arc(L.cx, L.cy, R2, 0, 6.283); g.stroke(); }
      }
      g.restore();
    }

    function subPath(g, tr_, l0, l1) {
      var pts = tr_.pts, cum = tr_.cum, i, started_ = false;
      for (i = 1; i < pts.length; i++) {
        if (cum[i] <= l0) continue;
        if (cum[i - 1] >= l1) break;
        var sl = cum[i] - cum[i - 1] || 1;
        var ka = sat((l0 - cum[i - 1]) / sl), kb = sat((l1 - cum[i - 1]) / sl);
        var xa = lerp(pts[i - 1][0], pts[i][0], ka), ya = lerp(pts[i - 1][1], pts[i][1], ka);
        var xb = lerp(pts[i - 1][0], pts[i][0], kb), yb = lerp(pts[i - 1][1], pts[i][1], kb);
        if (!started_) { g.moveTo(xa, ya); started_ = true; }
        g.lineTo(xb, yb);
      }
    }
    function drawCircuits(g, t, tr_, reduced_) {
      if (t < 500) return;
      var T = built.traces, tau = t - T_IMPACT, pre = easeOutCubic((t - 500) / 600) * 0.07, i, k;
      g.save(); g.lineCap = "round"; g.lineJoin = "round";
      for (i = 0; i < T.length; i++) {
        var c = T[i], head = tau > 0 ? L.speed * (tau - c.delay) : -1;
        // dim base
        g.beginPath(); subPath(g, c, 0, c.total); g.strokeStyle = rgba(CYAN, pre); g.lineWidth = 1; g.stroke();
        if (head <= 0) continue;
        var lit = Math.min(head, c.total);
        g.save(); g.globalCompositeOperation = "lighter";
        g.beginPath(); subPath(g, c, 0, lit); g.strokeStyle = rgba(CYAN, 0.3); g.lineWidth = 1.4; g.stroke();
        g.beginPath(); subPath(g, c, 0, lit); g.strokeStyle = rgba(CYAN, 0.06); g.lineWidth = 6; g.stroke();
        if (head < c.total + 120) {
          var tail = Math.max(0, lit - 110);
          g.beginPath(); subPath(g, c, tail, lit); g.strokeStyle = rgba(WHITE, 0.9); g.lineWidth = 2; g.stroke();
          g.beginPath(); subPath(g, c, tail, lit); g.strokeStyle = rgba(AMBER, 0.45); g.lineWidth = 6; g.stroke();
        }
        // nodes
        for (k = 0; k < c.nodes.length; k++) {
          var ni = c.nodes[k], arr = c.cum[ni];
          if (head < arr) continue;
          var age = (head - arr) / L.speed;
          var glow = Math.exp(-age / 260), col = (ni % 2) ? AMBER : CYAN, nx = c.pts[ni][0], ny = c.pts[ni][1];
          var rad = 2.6 + (ni === c.pts.length - 1 ? 1.6 : 0);
          g.fillStyle = rgba(col, 0.1 + 0.5 * glow); g.beginPath(); g.arc(nx, ny, rad + 7 * glow, 0, 6.283); g.fill();
          g.strokeStyle = rgba(col, 0.55 + 0.4 * glow); g.lineWidth = 1.2; g.beginPath(); g.arc(nx, ny, rad, 0, 6.283); g.stroke();
          g.fillStyle = rgba(WHITE, 0.4 + 0.6 * glow); g.beginPath(); g.arc(nx, ny, 1.3 + glow, 0, 6.283); g.fill();
        }
        // ambient packets once the surge has passed
        if (head > c.total && !reduced_) {
          var pk = ((tr_ * 0.00028 * L.diag + i * 97) % (c.total + 160)) - 40;
          if (pk > 0 && pk < c.total) {
            g.beginPath(); subPath(g, c, Math.max(0, pk - 36), pk); g.strokeStyle = rgba(WHITE, 0.55); g.lineWidth = 1.6; g.stroke();
          }
        }
        g.restore();
      }
      g.restore();
    }

    function drawSparks(g, tau) {
      if (tau < 0) return;
      var S = built.sparks;
      g.save(); g.globalCompositeOperation = "lighter"; g.lineCap = "round";
      for (var i = 0; i < S.length; i++) {
        var s = S[i];
        if (tau > s.life) continue;
        var k = 260, d = k * (1 - Math.exp(-tau / k)), d0 = k * (1 - Math.exp(-Math.max(0, tau - 28) / k));
        var x = s.ox + s.dx * s.v * d, y = s.oy + s.dy * s.v * d + s.g * tau * tau * L.speed * 900;
        var x0 = s.ox + s.dx * s.v * d0, y0 = s.oy + s.dy * s.v * d0 + s.g * (tau - 28) * (tau - 28) * L.speed * 900;
        var al = Math.pow(1 - tau / s.life, 1.3);
        var hx = x - (x - x0) * (s.len / Math.max(1, Math.hypot(x - x0, y - y0))), hy = y - (y - y0) * (s.len / Math.max(1, Math.hypot(x - x0, y - y0)));
        var gr = g.createLinearGradient(hx, hy, x, y);
        gr.addColorStop(0, rgba(s.c, 0)); gr.addColorStop(1, rgba(s.c, al));
        g.strokeStyle = gr; g.lineWidth = s.w;
        g.beginPath(); g.moveTo(hx, hy); g.lineTo(x, y); g.stroke();
        g.fillStyle = rgba(WHITE, al * 0.9); g.beginPath(); g.arc(x, y, s.w * 0.8, 0, 6.283); g.fill();
      }
      g.restore();
    }

    function drawBrandBacking(g, t) {
      if (t < T_BRAND) return;
      // soft dark pool behind the lettering keeps it readable over the circuits (drawn BEHIND the bolt)
      var fs = L.fs, bw = Math.max(L.tw, L.stw) * 0.8, by = L.brandBase - fs * 0.15;
      var a = 0.72 * easeOutCubic((t - T_BRAND) / 400);
      var bk = g.createRadialGradient(L.cx, by, 0, L.cx, by, bw);
      bk.addColorStop(0, "rgba(4,9,19," + a + ")"); bk.addColorStop(0.6, "rgba(4,9,19," + (a * 0.55) + ")"); bk.addColorStop(1, "rgba(4,9,19,0)");
      g.fillStyle = bk; g.beginPath(); g.arc(L.cx, by, bw, 0, 6.283); g.fill();
    }

    function drawBrand(g, t, tr_) {
      if (t < T_BRAND) return;
      var fs = L.fs, cx = L.cx, base = fs * 1.08, i, any = false;
      tg.setTransform(dpr, 0, 0, dpr, 0, 0);
      tg.clearRect(0, 0, L.tcw, L.tch);
      tg.font = L.font; tg.textBaseline = "alphabetic";
      var gw = tg.createLinearGradient(0, base - fs * 0.75, 0, base);
      gw.addColorStop(0, "#FFFFFF"); gw.addColorStop(1, "#CFE6FF");
      var ga = tg.createLinearGradient(0, base - fs * 0.75, 0, base);
      ga.addColorStop(0, "#FFD87F"); ga.addColorStop(1, "#FF9A22");
      for (i = 0; i < L.word.length; i++) {
        var p = easeOutCubic((t - (T_BRAND + i * 38)) / 280);
        if (p <= 0) continue;
        any = true;
        tg.globalAlpha = p; tg.fillStyle = i < 6 ? gw : ga;
        tg.fillText(L.word[i], L.pad + L.xs[i], base + (1 - p) * fs * 0.22);
      }
      tg.globalAlpha = 1;
      if (!any) return;
      // light sweep restricted to the lettering
      var sw = (t - T_SWEEP0) / (T_SWEEP1 - T_SWEEP0);
      if (sw > 0 && sw < 1) {
        var e = easeInOutQuart(sw) , x = lerp(-fs * 1.2, L.tcw + fs * 0.4, e), w = fs * 0.55, sk = fs * 0.5;
        tg.save(); tg.globalCompositeOperation = "source-atop";
        var gs = tg.createLinearGradient(x, 0, x + w, 0);
        gs.addColorStop(0, "rgba(255,255,255,0)"); gs.addColorStop(0.55, "rgba(255,255,255,0.95)"); gs.addColorStop(0.62, "rgba(255,255,255,1)"); gs.addColorStop(1, "rgba(255,255,255,0)");
        tg.fillStyle = gs; tg.beginPath(); tg.moveTo(x + sk, 0); tg.lineTo(x + w + sk, 0); tg.lineTo(x + w, L.tch); tg.lineTo(x, L.tch); tg.closePath(); tg.fill();
        tg.restore();
      }
      var dx = cx - L.tcw / 2, dy = L.brandBase - base;
      g.save();
      g.shadowColor = rgba(CYAN, 0.55); g.shadowBlur = fs * 0.35 * dpr;
      g.drawImage(tc, 0, 0, tc.width, tc.height, dx, dy, L.tcw, L.tch);
      g.restore();
      g.drawImage(tc, 0, 0, tc.width, tc.height, dx, dy, L.tcw, L.tch);

      // hairline under the lettering
      var lp = easeOutCubic((t - 2150) / 500);
      if (lp > 0) {
        var ly = L.brandBase + fs * 0.14, half = L.tw * 0.5 * lp;
        var gl = g.createLinearGradient(cx - half, 0, cx + half, 0);
        gl.addColorStop(0, rgba(CYAN, 0)); gl.addColorStop(0.3, rgba(CYAN, 0.9)); gl.addColorStop(0.7, rgba(AMBER, 0.9)); gl.addColorStop(1, rgba(AMBER, 0));
        g.fillStyle = gl; g.fillRect(cx - half, ly, half * 2, 1.5);
      }
      // subtitle
      if (t > T_SUB) {
        g.save(); g.font = L.subFont; g.textBaseline = "alphabetic";
        var xx = cx - L.stw / 2;
        for (i = 0; i < L.subTxt.length; i++) {
          var sp = easeOutCubic((t - T_SUB - i * 12) / 260);
          if (sp > 0) { g.fillStyle = rgba([156, 196, 232], sp * 0.95); g.fillText(L.subTxt[i], xx, L.subY + (1 - sp) * 5); }
          xx += L.sws[i] + L.subTrack;
        }
        g.restore();
      }
    }

    function drawSeam(g, t) {
      if (t < T_SPLIT) return;
      var p = easeOutCubic((t - T_SPLIT) / 170), fade = 1 - sat((t - T_OPEN - 80) / 380);
      if (fade <= 0) return;
      var w = Math.max(1.6, L.B * 0.016);
      bolt3(g, built.seam, p, w, fade, CYAN);
      for (var i = 0; i < built.seamBranches.length; i++) {
        var bp = sat((p - 0.1 - i * 0.1) / 0.5);
        if (bp > 0) bolt3(g, built.seamBranches[i], bp, w * 0.6, 0.85 * fade, CYAN);
      }
    }

    function renderScene(t, tr_, reducedFrame) {
      var g = sg, tau = t - T_IMPACT;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.globalCompositeOperation = "source-over"; g.globalAlpha = 1; g.shadowBlur = 0;
      g.fillStyle = L.bg; g.fillRect(0, 0, vw, vh);
      var sx = 0, sy = 0;
      if (!reducedFrame && tau > 0 && tau < 450) {
        var a = L.shake * Math.exp(-tau / 105);
        sx = Math.sin(tau * 0.19) * a; sy = Math.cos(tau * 0.27 + 1) * a * 0.6;
      }
      g.save(); g.translate(sx, sy);
      drawGrid(g, t, tr_, tau);
      if (t < T_IMPACT + 80) { drawParticles(g, t); drawCore(g, t); }
      drawCircuits(g, t, tr_, reducedFrame);
      drawShock(g, tau);
      drawBrandBacking(g, t);
      drawLeader(g, t);
      drawBolt(g, t, tr_);
      drawArcs(g, t, tr_);
      drawSparks(g, tau);
      drawBrand(g, t, tr_);
      g.restore();
      // single soft impact flash
      if (tau > 0 && tau < 700 && !reducedFrame) {
        var f = (1 - Math.exp(-tau / 22)) * Math.exp(-tau / 160) * 0.32;
        g.save(); g.globalCompositeOperation = "lighter";
        var fg = g.createRadialGradient(L.cx, L.cy, 0, L.cx, L.cy, L.B * 2.6);
        fg.addColorStop(0, "rgba(255,255,255," + f + ")"); fg.addColorStop(0.4, rgba(CYAN, f * 0.45)); fg.addColorStop(1, rgba(CYAN, 0));
        g.fillStyle = fg; g.fillRect(0, 0, vw, vh);
        g.restore();
      }
      drawSeam(g, t);
      g.fillStyle = L.vg; g.fillRect(0, 0, vw, vh);
    }

    function composite(t) {
      var m = ctx;
      m.setTransform(1, 0, 0, 1, 0, 0);
      m.clearRect(0, 0, canvas.width, canvas.height);
      if (t < T_OPEN) {
        m.drawImage(sc, 0, 0);
        return;
      }
      var prog = easeInOutQuart((t - T_OPEN) / (T_END - T_OPEN));
      var seam = built.seam, off = (vw / 2 + built.amp + 40) * prog;
      m.setTransform(dpr, 0, 0, dpr, 0, 0);
      var side, i;
      for (side = -1; side <= 1; side += 2) {
        m.save();
        m.translate(side * off, 0);
        m.beginPath();
        m.moveTo(side < 0 ? -50 : vw + 50, -12);
        for (i = 0; i < seam.length; i++) m.lineTo(seam[i][0], seam[i][1]);
        m.lineTo(side < 0 ? -50 : vw + 50, vh + 12);
        m.closePath();
        m.clip();
        m.drawImage(sc, 0, 0, sc.width, sc.height, 0, 0, vw, vh);
        // glowing broken edge
        var ea = 1 - sat(prog * 1.6);
        if (ea > 0) {
          m.globalCompositeOperation = "lighter"; m.lineJoin = "round";
          m.beginPath(); for (i = 0; i < seam.length; i++) { if (i) m.lineTo(seam[i][0], seam[i][1]); else m.moveTo(seam[i][0], seam[i][1]); }
          m.strokeStyle = rgba(AMBER, 0.5 * ea); m.lineWidth = 9; m.stroke();
          m.strokeStyle = rgba(CYAN, 0.8 * ea); m.lineWidth = 3.5; m.stroke();
          m.strokeStyle = rgba(WHITE, 0.95 * ea); m.lineWidth = 1.4; m.stroke();
        }
        m.restore();
      }
    }

    /* ---------- loop ---------- */
    function appBusy() {
      var a = D.querySelector('[data-testid="stApp"]');
      return !!(a && a.getAttribute("data-test-script-state") === "running");
    }
    function frame(now) {
      if (!alive) return;
      try {
        if (!started) { started = now; last = now; }
        var dt = Math.min(50, Math.max(0, now - last)); last = now;
        tr += dt;
        if (skipRequested && tl < T_SPLIT) { tl = T_SPLIT; released = true; skipRequested = false; }
        tl += dt;
        if (!released && tl >= T_SPLIT - 1) {
          holdMs += dt;
          if (holdMs >= MAX_APP_WAIT || !appBusy()) released = true;
          else tl = T_SPLIT - 1;
        }
        renderScene(tl, tr, false);
        composite(tl);
        if (!firstFrame) { firstFrame = true; hideCover(); }
        if (tl >= T_SPLIT && overlay.style.pointerEvents !== "none") {
          // dashboard becomes interactive the moment the seam strikes
          overlay.style.pointerEvents = "none"; overlay.style.background = "transparent";
        }
        if (tl >= T_END) { cleanup(); return; }
        raf = W.requestAnimationFrame(frame);
      } catch (err) {
        try { console.warn("[NeuralGrid intro] stopped:", err); } catch (e2) { /* ignore */ }
        cleanup();
      }
    }

    function onResize() {
      if (!alive || !canvas) return;
      try { layout(); } catch (e) { cleanup(); }
    }
    function onKey(ev) { if (ev.key === "Escape" || ev.key === "Enter" || ev.key === " ") { skipRequested = true; } }
    function onSkip() { skipRequested = true; }

    /* ---------- boot ---------- */
    try {
      overlay = D.createElement("div");
      overlay.id = OVERLAY_ID;
      overlay.setAttribute("aria-hidden", "true");
      overlay.style.cssText = "position:fixed;left:0;top:0;width:100%;height:100%;z-index:2147483000;background:#040913;" +
        "pointer-events:auto;overflow:hidden;margin:0;padding:0;border:0;touch-action:manipulation;";
      canvas = D.createElement("canvas");
      canvas.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;display:block;";
      overlay.appendChild(canvas);
      ctx = canvas.getContext("2d");
      sc = D.createElement("canvas"); sg = sc.getContext("2d");
      tc = D.createElement("canvas"); tg = tc.getContext("2d");
      if (!ctx || !sg || !tg) throw new Error("canvas 2d unavailable");
      layout();
      D.body.appendChild(overlay);
      W.addEventListener("resize", onResize);
      W.addEventListener("orientationchange", onResize);
      D.addEventListener("keydown", onKey, true);
      overlay.addEventListener("pointerdown", onSkip);

      hardTimer = setTimeout(cleanup, HARD_TIMEOUT);
      initTimer = setTimeout(function () { if (!firstFrame) cleanup(); }, 1600);

      if (reduced) {
        // short, simple reveal: one static composed frame, then straight to the dashboard
        renderScene(2900, 0, true);
        composite(2900);
        hideCover(); firstFrame = true;
        endTimer = setTimeout(cleanup, 750);
      } else {
        raf = W.requestAnimationFrame(frame);
      }
    } catch (err) {
      try { console.warn("[NeuralGrid intro] init failed:", err); } catch (e3) { /* ignore */ }
      cleanup();
    }
  }

  /* ---------- entry ---------- */
  var mode = OPTS && OPTS.mode;
  var played = false;
  try { played = W.sessionStorage.getItem(STORE_KEY) === "1"; } catch (e) { played = false; }
  if (mode === "auto" && played) {
    hideCoverNow();
    var s = D.getElementById("ng-intro-script"); if (s && s.parentNode) s.parentNode.removeChild(s);
    return;
  }
  try { W.sessionStorage.setItem(STORE_KEY, "1"); } catch (e) { /* storage blocked: fine */ }
  start();
})(%OPTS%);

"""

NG_INTRO_COVER_HTML = """
<style>
.ng-intro-cover {
    position: fixed; inset: 0; z-index: 2147482990;
    background: radial-gradient(900px 600px at 50% 42%, #0C2140 0%, #071428 45%, #040913 100%);
    animation: ng-cover-failsafe 5.5s steps(1, end) forwards;
}
@keyframes ng-cover-failsafe {
    0% { visibility: visible; }
    100% { visibility: hidden; pointer-events: none; }
}
[data-testid="stElementContainer"]:has(.ng-intro-cover),
.element-container:has(.ng-intro-cover),
[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]),
.element-container:has(> iframe[title*="components.v1.html"]) {
    position: absolute; width: 0; height: 0; margin: 0; overflow: hidden;
}
</style>
<div class="ng-intro-cover" aria-hidden="true"></div>
"""

NG_INTRO_BOOT_HTML = """<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0"><script>
(function () {
  var code = __PAYLOAD__;
  function hideCover(w) {
    try {
      var d = w.document;
      if (d.getElementById("ng-intro-cover-hide")) { return; }
      var st = d.createElement("style");
      st.id = "ng-intro-cover-hide";
      st.textContent = ".ng-intro-cover{display:none !important;}";
      d.head.appendChild(st);
    } catch (e) {}
  }
  try {
    var P = window.parent, d = P.document;
    var old = d.getElementById("ng-intro-script");
    if (old && old.parentNode) { old.parentNode.removeChild(old); }
    var s = d.createElement("script");
    s.id = "ng-intro-script";
    s.textContent = code;
    d.head.appendChild(s);
    // safety net: if the overlay never appeared, make sure the cover goes away
    setTimeout(function () {
      if (!d.getElementById("ng-intro-overlay")) { hideCover(P); }
    }, 2500);
  } catch (e) {
    hideCover(window.parent);
  }
})();
</script></body></html>"""


def request_intro_replay() -> None:
    """Sidebar button callback: runs before the script reruns."""
    st.session_state["ng_intro_pending"] = "replay"
    st.session_state["ng_intro_nonce"] = st.session_state.get("ng_intro_nonce", 0) + 1


def render_opening_sequence(mode: str, nonce: int) -> None:
    """Emit the cover plus the bootstrap iframe. Never sleeps or blocks."""
    code = NG_INTRO_JS.replace(
        "%OPTS%", json.dumps({"mode": mode, "nonce": nonce})
    )
    payload = json.dumps(code).replace("</", "<\\/")
    st.markdown(NG_INTRO_COVER_HTML, unsafe_allow_html=True)
    components.html(
        NG_INTRO_BOOT_HTML.replace("__PAYLOAD__", payload), height=0
    )


_intro_mode = None

if not st.session_state.get("neuralgrid_intro_shown", False):
    _intro_mode = "auto"
    st.session_state["neuralgrid_intro_shown"] = True
elif st.session_state.pop("ng_intro_pending", None) == "replay":
    _intro_mode = "replay"

if _intro_mode:
    render_opening_sequence(_intro_mode, st.session_state.get("ng_intro_nonce", 0))


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

    :root {
        --bg: #07090D;
        --surface: #0F1319;
        --surface-2: #141A22;
        --border: #1E2530;
        --border-2: #2A3342;
        --amber: #F5A524;
        --orange: #FF7A1A;
        --sky: #38BDF8;
        --green: #34D399;
        --text: #F1F5F9;
        --muted: #8B97A8;
        --faint: #5B6677;
    }

    html, body, .stApp, [class*="css"] {
        font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(1100px 500px at 100% -10%, rgba(245,165,36,.07), transparent 60%),
            radial-gradient(900px 500px at -10% 110%, rgba(56,189,248,.05), transparent 60%),
            var(--bg);
        color: var(--text);
    }

    .block-container {
        max-width: 1480px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, h5 {
        color: var(--text) !important;
        letter-spacing: -0.02em;
        font-weight: 700 !important;
    }

    h4 { font-size: 1.05rem !important; }

    p, label, span, div { color: inherit; }

    [data-testid="stCaptionContainer"],
    .stCaption, small {
        color: var(--muted) !important;
    }

    hr { border-color: var(--border) !important; }

    /* ---------- sidebar ---------- */

    [data-testid="stSidebar"] {
        background: #090C11;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div { background: transparent; }

    [data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        width: 100%;
        padding: 10px 14px;
        border-radius: 10px;
        border: 1px solid transparent;
        color: var(--muted);
        font-weight: 600;
        font-size: .93rem;
        transition: all .15s ease;
        cursor: pointer;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: var(--surface);
        color: var(--text);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(245,165,36,.16), rgba(245,165,36,.04));
        border-color: rgba(245,165,36,.35);
        color: var(--amber);
    }

    /* ---------- horizontal mode chips (main area) ---------- */

    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] { gap: 8px; }

    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 8px 18px;
        color: var(--muted);
        font-weight: 600;
        font-size: .88rem;
        cursor: pointer;
        transition: all .15s ease;
    }

    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:hover {
        border-color: var(--border-2);
        color: var(--text);
    }

    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(95deg, var(--amber), var(--orange));
        border-color: transparent;
        color: #1A1203;
    }

    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) * {
        color: #1A1203 !important;
    }

    /* ---------- brand ---------- */

    .dg-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 6px 4px 18px 4px;
    }

    .dg-logo {
        width: 40px;
        height: 40px;
        border-radius: 11px;
        background: linear-gradient(135deg, var(--amber), var(--orange));
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.3rem;
        color: #1A1203;
        box-shadow: 0 6px 20px rgba(245,165,36,.35);
    }

    .dg-brand-name {
        font-size: 1.2rem;
        font-weight: 800;
        color: var(--text);
        letter-spacing: -0.02em;
        line-height: 1.1;
    }

    .dg-brand-name span { color: var(--amber); }

    .dg-brand-tag {
        font-size: .66rem;
        letter-spacing: .18em;
        color: var(--faint);
        font-weight: 700;
        margin-top: 3px;
    }

    .dg-nav-label {
        font-size: .68rem;
        letter-spacing: .16em;
        font-weight: 700;
        color: var(--faint);
        text-transform: uppercase;
        margin: 6px 4px 8px 4px;
    }

    .dg-live {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 10px 12px;
        border: 1px solid var(--border);
        border-radius: 10px;
        background: var(--surface);
        font-size: .8rem;
        color: var(--muted);
    }

    .dg-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--green);
        box-shadow: 0 0 0 4px rgba(52,211,153,.15);
    }

    /* ---------- hero and page header ---------- */

    .dg-hero {
        position: relative;
        overflow: hidden;
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 34px 36px;
        margin-bottom: 26px;
        background:
            radial-gradient(600px 260px at 90% 0%, rgba(245,165,36,.20), transparent 65%),
            linear-gradient(135deg, #10151D 0%, #0B0F15 100%);
    }

    .dg-hero::before {
        content: "";
        position: absolute;
        inset: 0;
        background-image:
            linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
        background-size: 38px 38px;
        mask-image: linear-gradient(90deg, transparent 0%, #000 70%);
        -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 70%);
        pointer-events: none;
    }

    .dg-hero > * { position: relative; }

    .dg-eyebrow {
        color: var(--amber);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .18em;
        text-transform: uppercase;
    }

    .dg-hero h1 {
        margin: 8px 0 10px 0;
        font-size: 2.5rem;
        line-height: 1.12;
        font-weight: 800 !important;
        background: linear-gradient(95deg, #FFFFFF 30%, #FFC56B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .dg-hero p {
        color: #A9B4C4;
        max-width: 640px;
        font-size: 1rem;
        margin: 0 0 18px 0;
    }

    .dg-chips { display: flex; gap: 8px; flex-wrap: wrap; }

    .dg-chip {
        padding: 6px 12px;
        border-radius: 999px;
        border: 1px solid var(--border-2);
        background: rgba(255,255,255,.03);
        color: #C5CFDD;
        font-size: .76rem;
        font-weight: 600;
    }

    .dg-page-head {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 16px;
        padding-bottom: 14px;
        margin-bottom: 18px;
        border-bottom: 1px solid var(--border);
    }

    .dg-page-head h2 {
        padding: 0 !important;
        margin: 4px 0 0 0 !important;
        font-size: 1.8rem !important;
        line-height: 1.2 !important;
        font-weight: 800 !important;
    }

    .dg-page-sub {
        color: var(--muted);
        font-size: .92rem;
        margin-top: 6px;
        line-height: 1.4;
    }

    /* ---------- section header ---------- */

    .dg-section {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 26px 0 12px 0;
    }

    .dg-section-bar {
        width: 4px;
        height: 18px;
        border-radius: 2px;
        background: linear-gradient(180deg, var(--amber), var(--orange));
    }

    .dg-section-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .dg-section-sub {
        font-size: .82rem;
        color: var(--faint);
        margin-left: 4px;
    }

    /* ---------- KPI card ---------- */

    .dg-kpi {
        position: relative;
        overflow: hidden;
        background: linear-gradient(160deg, var(--surface-2) 0%, var(--surface) 100%);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 18px 20px 16px 20px;
        height: 100%;
        transition: border-color .15s ease, transform .15s ease;
    }

    .dg-kpi:hover {
        border-color: var(--border-2);
        transform: translateY(-1px);
    }

    .dg-kpi::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: var(--accent, #F5A524);
    }

    .dg-kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .dg-kpi-label {
        color: var(--muted);
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
    }

    .dg-kpi-icon {
        width: 28px;
        height: 28px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: .9rem;
        color: var(--accent, #F5A524);
        background: rgba(255,255,255,.04);
        border: 1px solid var(--border);
    }

    .dg-kpi-value {
        font-family: 'JetBrains Mono', ui-monospace, monospace;
        color: var(--text);
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.2;
        margin-top: 10px;
        letter-spacing: -0.03em;
    }

    .dg-kpi-unit {
        font-family: 'Inter', sans-serif;
        color: var(--muted);
        font-size: .9rem;
        font-weight: 600;
        margin-left: 6px;
        letter-spacing: 0;
    }

    .dg-kpi-sub {
        color: var(--faint);
        font-size: .78rem;
        margin-top: 4px;
    }

    /* ---------- containers and inputs ---------- */

    div[data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 14px;
        background: var(--surface);
    }

    div[data-testid="stExpander"] summary { font-weight: 600; }

    [data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid var(--border);
        background: var(--surface);
    }

    [data-testid="stFileUploaderDropzone"] {
        background: var(--surface);
        border: 1px dashed var(--border-2);
        border-radius: 12px;
    }

    [data-baseweb="input"] > div,
    [data-baseweb="select"] > div,
    [data-baseweb="textarea"] > div {
        background: var(--surface) !important;
        border-color: var(--border-2) !important;
        border-radius: 10px !important;
    }

    [data-baseweb="input"] > div:focus-within,
    [data-baseweb="select"] > div:focus-within {
        border-color: var(--amber) !important;
    }

    /* ---------- buttons ---------- */

    .stButton > button,
    .stDownloadButton > button {
        border: none;
        border-radius: 11px;
        color: #1A1203;
        background: linear-gradient(95deg, var(--amber), var(--orange));
        font-weight: 700;
        letter-spacing: .01em;
        min-height: 2.8rem;
        box-shadow: 0 8px 24px rgba(245,165,36,.20);
        transition: all .18s ease;
    }

    .stButton > button p,
    .stDownloadButton > button p {
        color: #1A1203 !important;
        font-weight: 700;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        color: #1A1203;
        filter: brightness(1.08);
        transform: translateY(-1px);
        box-shadow: 0 12px 28px rgba(245,165,36,.30);
    }

    .stButton > button:disabled {
        background: #1E2530;
        color: var(--faint);
        box-shadow: none;
    }

    /* ---------- sidebar replay control (quiet, secondary) ---------- */

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        min-height: 2.5rem;
        background: transparent;
        border: 1px solid var(--border-2);
        box-shadow: none;
    }

    [data-testid="stSidebar"] .stButton > button p {
        color: var(--muted) !important;
        font-size: .85rem;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: rgba(245,165,36,.5);
        background: rgba(245,165,36,.07);
        box-shadow: none;
        filter: none;
    }

    [data-testid="stSidebar"] .stButton > button:hover p {
        color: var(--amber) !important;
    }

    /* ---------- tabs ---------- */

    [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid var(--border);
    }

    [data-baseweb="tab"] {
        color: var(--muted);
        padding: 10px 16px;
        font-weight: 600;
    }

    [aria-selected="true"][data-baseweb="tab"] { color: var(--amber) !important; }

    [data-baseweb="tab-highlight"] { background-color: var(--amber) !important; }

    /* ---------- tables ---------- */

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    /* ---------- footer ---------- */

    .dg-footer {
        margin-top: 10px;
        padding: 18px 0 4px 0;
        border-top: 1px solid var(--border);
        color: var(--faint);
        font-size: .78rem;
        line-height: 1.6;
    }

    .dg-footer b { color: var(--muted); }

    /* ---------- header, sidebar toggle, radio circles ---------- */

    [data-testid="stToolbarActions"],
    [data-testid="stMainMenu"],
    [data-testid="stAppDeployButton"],
    .stDeployButton,
    footer {
        display: none !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
        backdrop-filter: none !important;
    }

    [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"] {
        visibility: visible !important;
        display: flex !important;
        opacity: 1 !important;
        align-items: center;
        justify-content: center;
        background: linear-gradient(95deg, #F5A524, #FF7A1A) !important;
        border-radius: 10px !important;
        box-shadow: 0 6px 18px rgba(245,165,36,.30);
    }

    [data-testid="stExpandSidebarButton"] *,
    [data-testid="collapsedControl"] * {
        color: #1A1203 !important;
        fill: #1A1203 !important;
    }

    [data-testid="stSidebarCollapseButton"] button { color: var(--muted) !important; }

    [role="radiogroup"] label[data-baseweb="radio"] > div:first-of-type {
        display: none !important;
    }

    [role="radiogroup"] label[data-baseweb="radio"] input {
        position: absolute !important;
        opacity: 0 !important;
        width: 0 !important;
        height: 0 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        margin: 0 !important;
        min-height: 44px;
        display: flex;
        align-items: center;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label p {
        margin: 0 !important;
        font-size: .93rem;
    }

    [data-testid="stSidebarContent"] { overflow-x: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# 3. CACHED DATA AND MODEL HELPERS
# ============================================================================


def delhi_now() -> pd.Timestamp:
    return pd.Timestamp(
        datetime.now(
            ZoneInfo("Asia/Kolkata")
        ).replace(tzinfo=None)
    )


def find_five_minute_file() -> Path | None:

    if not DATA_DIR.exists():
        return None

    matches = sorted(DATA_DIR.glob(FIVE_MINUTE_PATTERN))

    matches = [
        p for p in matches
        if "template" not in p.name.lower()
    ]

    if matches:
        return matches[0]

    fallback = sorted(DATA_DIR.glob("powerdemand*.csv"))

    fallback = [
        p for p in fallback
        if "template" not in p.name.lower()
    ]

    return fallback[0] if fallback else None


@st.cache_data(show_spinner=False)
def load_daily_actuals() -> pd.DataFrame:

    if not INTEGRATED_FILE.exists():
        return pd.DataFrame()

    df=ng.grid(ng.read_csv(INTEGRATED_FILE),'D',ng.TZ)
    df.index=df.index.tz_localize(None);df.index.name='date'
    return df.reset_index()



@st.cache_data(show_spinner=False)
def load_daily_weather_history() -> pd.DataFrame:

    if not DAILY_WEATHER_FILE.exists():
        return pd.DataFrame()

    weather = pd.read_csv(DAILY_WEATHER_FILE)

    if "date" not in weather.columns:
        return pd.DataFrame()

    weather["date"] = pd.to_datetime(
        weather["date"],
        errors="coerce",
    )

    for column in DAILY_WEATHER_COLUMNS:
        if column in weather.columns:
            weather[column] = pd.to_numeric(
                weather[column],
                errors="coerce",
            )

    return (
        weather.dropna(subset=["date"])
        .sort_values("date")
    )


@st.cache_data(show_spinner=False)
def load_five_minute_file(path_string: str) -> tuple[pd.DataFrame, dict]:
    return read_demand_csv(path_string)


def monthly_daily_weather_baseline(forecast_date) -> dict[str, float]:

    weather = load_daily_weather_history()

    if weather.empty:
        raise FileNotFoundError(
            "Daily weather history is not available."
        )

    available = [
        c for c in DAILY_WEATHER_COLUMNS
        if c in weather.columns
    ]

    if len(available) != len(DAILY_WEATHER_COLUMNS):
        missing = sorted(
            set(DAILY_WEATHER_COLUMNS) - set(available)
        )

        raise ValueError(
            "Daily weather history is missing: "
            + ", ".join(missing)
        )

    month = pd.Timestamp(forecast_date).month

    month_rows = weather.loc[
        weather["date"].dt.month == month,
        available,
    ]

    if month_rows.empty:
        month_rows = weather[available]

    baseline = month_rows.mean(numeric_only=True)

    if baseline.isna().any():
        raise ValueError(
            "Could not calculate complete monthly weather defaults."
        )

    return {
        key: float(value)
        for key, value in baseline.to_dict().items()
    }


@st.cache_data(show_spinner=False, ttl=3600)
def cached_next_day_forecast(start_text: str):

    result, _ = forecast_daily(
        start_text,
        1,
        weather_overrides=None,
        future_weather_df=None,
    )

    row = result.iloc[0]

    return (
        pd.Timestamp(row["date"]),
        float(row["predicted_peak_demand_mw"]),
        float(row["predicted_daily_energy_mu"]),
    )


def build_daily_manual_overrides(
    baseline: dict[str, float],
    temp_mean: float,
    dew_point: float,
    humidity: float,
    wind_speed: float,
    wind_direction: float,
    pressure: float,
    precipitation: float,
    cloud_cover: float,
    solar_radiation: float,
) -> dict[str, float]:

    """Override selected features; unspecified fields retain month climatology."""

    temperature_shift = temp_mean - baseline["temp_mean_c"]
    direction_radians = np.deg2rad(wind_direction % 360)

    return {
        "temp_mean_c": float(temp_mean),
        "temp_min_c": float(
            baseline["temp_min_c"] + temperature_shift
        ),
        "temp_max_c": float(
            baseline["temp_max_c"] + temperature_shift
        ),
        "dew_point_mean_c": float(dew_point),
        "relative_humidity_mean_pct": float(humidity),
        "wind_speed_mean_kmh": float(wind_speed),
        "surface_pressure_mean_hpa": float(pressure),
        "wind_direction_sin": float(np.sin(direction_radians)),
        "wind_direction_cos": float(np.cos(direction_radians)),
        "precipitation_sum_mm": float(precipitation),
        "cloud_cover_mean_pct": float(cloud_cover),
        "shortwave_radiation_sum_wh_m2": float(solar_radiation),
    }


# ----------------------------------------------------------------------------
# Festival helpers
# ----------------------------------------------------------------------------


def builtin_festival_calendar() -> pd.DataFrame:

    rows = []

    for name, info in LUNAR_FESTIVALS.items():
        for date_text in info["dates"]:
            rows.append((pd.Timestamp(date_text), name, info["category"]))

    for name, (month, day) in FIXED_FESTIVALS.items():
        for year in CALENDAR_YEARS:
            rows.append(
                (pd.Timestamp(year=year, month=month, day=day), name, "Fixed-date")
            )

    return pd.DataFrame(rows, columns=["date", "festival", "category"])


@st.cache_data(show_spinner=False)
def load_festival_calendar(custom: tuple = ()) -> pd.DataFrame:

    calendar = builtin_festival_calendar()

    if FESTIVAL_CSV.exists():

        try:

            extra = pd.read_csv(FESTIVAL_CSV)
            extra.columns = [str(c).strip().lower() for c in extra.columns]

            name_column = (
                "festival" if "festival" in extra.columns else "name"
            )

            if "date" in extra.columns and name_column in extra.columns:

                extra_frame = pd.DataFrame(
                    {
                        "date": pd.to_datetime(extra["date"], errors="coerce"),
                        "festival": extra[name_column].astype(str).str.strip(),
                        "category": (
                            extra["category"].astype(str)
                            if "category" in extra.columns
                            else "Custom"
                        ),
                    }
                ).dropna(subset=["date"])

                calendar = pd.concat(
                    [calendar, extra_frame],
                    ignore_index=True,
                )

        except Exception as exc:

            st.warning(
                f"Could not read data/festival_calendar.csv ({exc}). "
                "Using built-in festival dates only."
            )

    if custom:

        custom_frame = pd.DataFrame(
            [
                (pd.Timestamp(date_text), name, "Custom")
                for date_text, name in custom
            ],
            columns=["date", "festival", "category"],
        )

        calendar = pd.concat(
            [calendar, custom_frame],
            ignore_index=True,
        )

    calendar["date"] = pd.to_datetime(calendar["date"]).dt.normalize()

    return (
        calendar.drop_duplicates(["date", "festival"])
        .sort_values("date")
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def festival_impact(daily: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:

    """Measure each past festival against normal days around it.

    Baseline = median of non-festival days within +/-10 days that are the
    same day type (weekday or weekend) as the festival.
    """

    if daily.empty or calendar.empty:
        return pd.DataFrame()

    series = (
        daily.set_index("date")[["peak_demand_met_mw", "energy_met_mu"]]
        .dropna(subset=["peak_demand_met_mw"])
        .sort_index()
    )

    blocked = set()

    for festival_date in calendar["date"]:
        for offset in (-1, 0, 1):
            blocked.add(festival_date + pd.Timedelta(days=offset))

    rows = []

    for item in calendar.itertuples():

        day = item.date

        if day not in series.index:
            continue

        window = series.loc[
            day - pd.Timedelta(days=10): day + pd.Timedelta(days=10)
        ]

        window = window[~window.index.isin(blocked)]

        weekend = day.dayofweek >= 5

        same_type = window[(window.index.dayofweek >= 5) == weekend]

        base = same_type if len(same_type) >= 4 else window

        if len(base) < 4:
            continue

        base_peak = float(base["peak_demand_met_mw"].median())
        base_energy = float(base["energy_met_mu"].median())

        actual_peak = float(series.at[day, "peak_demand_met_mw"])
        actual_energy = float(series.at[day, "energy_met_mu"])

        peak_effect = (
            (actual_peak / base_peak - 1) * 100
            if base_peak > 0 else np.nan
        )

        energy_effect = (
            (actual_energy / base_energy - 1) * 100
            if np.isfinite(base_energy) and base_energy > 0
            and np.isfinite(actual_energy)
            else np.nan
        )

        rows.append(
            {
                "date": day,
                "festival": item.festival,
                "year": day.year,
                "actual_peak_mw": actual_peak,
                "baseline_peak_mw": base_peak,
                "peak_effect_pct": peak_effect,
                "actual_energy_mu": actual_energy,
                "baseline_energy_mu": base_energy,
                "energy_effect_pct": energy_effect,
            }
        )

    return pd.DataFrame(rows)


def summarize_festival_impact(impact: pd.DataFrame) -> pd.DataFrame:

    if impact is None or impact.empty:
        return pd.DataFrame()

    return (
        impact.groupby("festival", as_index=False)
        .agg(
            years=("date", "count"),
            peak_effect_pct=("peak_effect_pct", "mean"),
            energy_effect_pct=("energy_effect_pct", "mean"),
        )
        .dropna(subset=["peak_effect_pct"])
        .sort_values("peak_effect_pct", ascending=False)
        .reset_index(drop=True)
    )


# ============================================================================
# 3B. UI COMPONENTS
# ============================================================================


def section(title: str, sub: str = ""):

    st.markdown(
        f"<div class='dg-section'><div class='dg-section-bar'></div>"
        f"<div class='dg-section-title'>{title}</div>"
        f"<div class='dg-section-sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def kpi_card(label, value, unit="", sub="", accent=AMBER, icon="⚡"):

    st.markdown(
        f'<div class="dg-kpi" style="--accent:{accent}">'
        f'<div class="dg-kpi-top">'
        f'<div class="dg-kpi-label">{label}</div>'
        f'<div class="dg-kpi-icon">{icon}</div>'
        f'</div>'
        f'<div class="dg-kpi-value">{value}'
        f'<span class="dg-kpi-unit">{unit}</span></div>'
        f'<div class="dg-kpi-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def freshness_accent(age_days) -> str:

    if age_days is None or not np.isfinite(age_days):
        return "#64748B"

    if age_days <= 2:
        return GREEN

    if age_days <= 7:
        return YELLOW

    return RED


def style_fig(fig, title=None, height=360):

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=title,
            font=dict(size=14, color="#E2E8F0"),
            x=0.01,
        ) if title else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,19,25,.9)",
        font=dict(
            family="Inter, sans-serif",
            color="#AEB9C9",
            size=12,
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#141A22",
            bordercolor="#2A3342",
            font=dict(color="#F1F5F9"),
        ),
        legend=dict(
            orientation="h",
            y=1.13,
            x=1,
            xanchor="right",
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=10, r=10, t=56, b=10),
    )

    fig.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
        title=None,
    )

    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
    )

    return fig


def make_demand_chart(
    actual_df,
    forecast_df,
    actual_column,
    forecast_column,
    title,
    y_label,
    history_days=60,
):

    fig = go.Figure()

    forecast = forecast_df[["date", forecast_column]].dropna()

    if (
        actual_df is not None
        and not actual_df.empty
        and actual_column in actual_df.columns
    ):
        actual = (
            actual_df[["date", actual_column]]
            .dropna()
            .tail(history_days)
        )

        fig.add_trace(
            go.Scatter(
                x=actual["date"],
                y=actual[actual_column],
                name="Actual",
                mode="lines",
                line=dict(color=SKY, width=2),
            )
        )

        if not actual.empty and not forecast.empty:

            last_actual = actual.iloc[-1]

            fig.add_trace(
                go.Scatter(
                    x=[
                        last_actual["date"],
                        forecast["date"].iloc[0],
                    ],
                    y=[
                        last_actual[actual_column],
                        forecast[forecast_column].iloc[0],
                    ],
                    mode="lines",
                    showlegend=False,
                    hoverinfo="skip",
                    line=dict(
                        color="#475569",
                        width=1.5,
                        dash="dot",
                    ),
                )
            )

    if len(forecast) > 1:

        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=forecast["date"].iloc[0],
            x1=forecast["date"].iloc[-1],
            y0=0,
            y1=1,
            fillcolor="rgba(245,165,36,.07)",
            line=dict(width=0),
            layer="below",
        )

    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast[forecast_column],
            name="Forecast",
            mode="lines+markers" if len(forecast) > 1 else "markers",
            line=dict(color=AMBER, width=2.6),
            marker=dict(
                size=14 if len(forecast) == 1 else 6,
                color=AMBER,
                line=dict(
                    color="rgba(245,165,36,.35)",
                    width=7 if len(forecast) == 1 else 0,
                ),
            ),
        )
    )

    if not forecast.empty:

        fig.add_shape(
            type="line",
            x0=forecast["date"].iloc[0],
            x1=forecast["date"].iloc[0],
            y0=0,
            y1=1,
            yref="paper",
            line=dict(
                color="#475569",
                width=1,
                dash="dot",
            ),
        )

    style_fig(fig, title)

    fig.update_yaxes(title_text=y_label)

    return fig


def festival_window_chart(result, fest_date, festival, column, title, y_label):

    fig = go.Figure()

    data = result[["date", column]].dropna()

    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data[column],
            name="Model forecast",
            mode="lines+markers",
            line=dict(color=AMBER, width=2.6),
            marker=dict(size=7, color=AMBER),
        )
    )

    hit = data[data["date"] == fest_date]

    if not hit.empty:

        fig.add_trace(
            go.Scatter(
                x=hit["date"],
                y=hit[column],
                name=festival,
                mode="markers",
                marker=dict(
                    size=16,
                    color=ORANGE,
                    line=dict(color="rgba(255,122,26,.35)", width=8),
                ),
            )
        )

        fig.add_shape(
            type="line",
            x0=fest_date,
            x1=fest_date,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#475569", width=1, dash="dot"),
        )

    style_fig(fig, title, height=340)

    fig.update_yaxes(title_text=y_label)

    return fig


def festival_impact_chart(summary):

    ordered = summary.sort_values("peak_effect_pct")

    colors = [
        GREEN if value >= 0 else RED
        for value in ordered["peak_effect_pct"]
    ]

    fig = go.Figure(
        go.Bar(
            x=ordered["peak_effect_pct"],
            y=ordered["festival"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in ordered["peak_effect_pct"]],
            textposition="outside",
            cliponaxis=False,
        )
    )

    style_fig(fig, None, height=max(300, 48 * len(ordered) + 90))

    fig.update_layout(hovermode="closest", showlegend=False)

    fig.update_xaxes(
        title_text="Average peak-demand effect vs normal days (%)",
        zeroline=True,
        zerolinecolor="#475569",
    )

    return fig


def next_festival(calendar: pd.DataFrame, today: pd.Timestamp):

    upcoming = calendar[calendar["date"] >= today]

    return upcoming.iloc[0] if not upcoming.empty else None


# ============================================================================
# 4. SIDEBAR AND COMMON HEADER
# ============================================================================

now = delhi_now()
today = now.normalize()
_source_version=tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for folder in [DATA_DIR,MODEL_DIR] for p in sorted(folder.glob('*')) if p.is_file())
if st.session_state.get('_source_version')!=_source_version:
    load_daily_actuals.clear();load_daily_weather_history.clear();load_five_minute_file.clear();cached_next_day_forecast.clear()
    for _key in ['daily_forecast_result','curve_forecast_result','festival_forecast']:
        st.session_state.pop(_key,None)
    st.session_state['_source_version']=_source_version
daily_actuals = load_daily_actuals()

with st.sidebar:

    st.markdown(
        """
        <div class="dg-brand">
          <div class="dg-logo">⚡</div>
          <div>
            <div class="dg-brand-name">Neural<span>Grid</span></div>
            <div class="dg-brand-tag">DEMAND INTELLIGENCE</div>
          </div>
        </div>
        <div class="dg-nav-label">Workspace</div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        list(NAV_ITEMS.keys()),
        format_func=lambda p: f"{NAV_ITEMS[p]}   {p}",
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)

    st.markdown(
        f"<div class='dg-live'><span class='dg-dot'></span>"
        f"<div>Delhi local time<br>"
        f"<b style='color:#E2E8F0'>{now:%d %b %Y · %I:%M %p}</b></div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    st.caption(
        "Forecasts are model estimates, not guaranteed actual demand."
    )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    st.button(
        "↻  Replay opening animation",
        key="ng_replay_intro",
        on_click=request_intro_replay,
    )


if page == "Overview":

    st.markdown(
        """
        <div class="dg-hero">
          <div class="dg-eyebrow">Delhi electricity demand platform</div>
          <h1>Grid intelligence,<br>made actionable.</h1>
          <p>
            Explore historical demand, generate short-term forecasts
            and model daily peak load and energy consumption
            for the Delhi grid.
          </p>
          <div class="dg-chips">
            <span class="dg-chip">Daily peak &amp; energy</span>
            <span class="dg-chip">Short-term curve</span>
            <span class="dg-chip">Festival planning</span>
            <span class="dg-chip">Weather scenarios</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

else:

    st.markdown(
        f"<div class='dg-page-head'><div>"
        f"<div class='dg-eyebrow'>NeuralGrid</div>"
        f"<h2>{page}</h2>"
        f"<div class='dg-page-sub'>{PAGE_SUBTITLES.get(page, '')}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )


# ============================================================================
# 5. OVERVIEW
# ============================================================================

if page == "Overview":

    if daily_actuals.empty:
        st.warning(
            "Integrated daily dataset is missing or "
            "does not contain the expected columns."
        )
        latest_daily_date = None
    else:
        latest_daily_date = latest_actual_date(daily_actuals)

    five_file = find_five_minute_file()

    overview_calendar = load_festival_calendar(
        tuple(st.session_state.get("custom_festivals", []))
    )

    upcoming_festival = next_festival(overview_calendar, today)

    missing_assets = [
        name for name, path in ASSET_CHECKS if not path.exists()
    ]

    ready_assets = len(ASSET_CHECKS) - len(missing_assets)

    section("System status", "Dataset coverage and model assets")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kpi_card(
            "Daily records",
            f"{len(daily_actuals):,}"
            if not daily_actuals.empty else "—",
            "",
            "Integrated daily dataset",
            AMBER,
            "▤",
        )

    with c2:
        kpi_card(
            "Latest daily actual",
            latest_daily_date.strftime("%d %b %Y")
            if latest_daily_date is not None else "—",
            "",
            "Most recent observed day",
            SKY,
            "◷",
        )

    with c3:
        if upcoming_festival is not None:
            kpi_card(
                "Next festival",
                f"{(upcoming_festival['date'] - today).days}",
                "days",
                f"{upcoming_festival['festival']} · "
                f"{upcoming_festival['date']:%d %b %Y}",
                ORANGE,
                "✦",
            )
        else:
            kpi_card("Next festival", "—", "", "No upcoming dates", ORANGE, "✦")

    with c4:
        kpi_card(
            "Models ready",
            f"{ready_assets}/{len(ASSET_CHECKS)}",
            "",
            "Daily, 5-minute and hourly models",
            GREEN if not missing_assets else RED,
            "◎",
        )

    if missing_assets:
        st.warning("Missing model files: " + ", ".join(missing_assets))

    # ------------------------------------------------------------------
    # Next-day forecast
    # ------------------------------------------------------------------

    section(
        "Next-day forecast",
        "Daily hybrid model, default weather assumptions",
    )

    if (
        daily_actuals.empty
        or not DAILY_PEAK_MODEL.exists()
        or not DAILY_ENERGY_MODEL.exists()
    ):

        st.info(
            "Next-day forecast needs the daily dataset and both daily models."
        )

    else:

        try:

            _start = max(
                today + pd.Timedelta(days=1),
                latest_actual_date(daily_actuals).normalize()
                + pd.Timedelta(days=1),
            )

            with st.spinner("Computing next-day forecast..."):

                _date, _peak, _energy = cached_next_day_forecast(
                    str(_start.date())
                )

            n1, n2, n3 = st.columns(3)

            with n1:
                kpi_card(
                    "Forecast peak",
                    f"{_peak:,.0f}",
                    "MW",
                    f"{_date:%A, %d %b %Y}",
                    AMBER,
                    "⚡",
                )

            with n2:
                kpi_card(
                    "Forecast energy",
                    f"{_energy:,.1f}",
                    "MU",
                    "Total for the day",
                    SKY,
                    "◎",
                )

            with n3:
                _lf = (
                    _energy * 1000 / (_peak * 24) * 100
                    if _peak > 0 else 0.0
                )
                kpi_card(
                    "Implied load factor",
                    f"{_lf:,.0f}",
                    "%",
                    "Average load ÷ peak load",
                    VIOLET,
                    "◐",
                )

        except Exception as exc:

            st.warning(f"Next-day forecast unavailable: {exc}")

    # ------------------------------------------------------------------
    # Data freshness
    # ------------------------------------------------------------------

    section(
        "Data freshness",
        "Green ≤ 2 days · Amber ≤ 7 days · Red older",
    )

    daily_age = (
        (today - latest_daily_date.normalize()).days
        if latest_daily_date is not None
        else None
    )

    weather_history = load_daily_weather_history()

    weather_latest = (
        pd.Timestamp(weather_history["date"].max())
        if not weather_history.empty
        else None
    )

    weather_age = (
        (today - weather_latest.normalize()).days
        if weather_latest is not None
        else None
    )

    five_latest = None
    five_age = None

    if five_file is not None:

        try:

            five_base, _ = load_five_minute_file(str(five_file))

            five_last_index = five_base["demand"].last_valid_index()

            if five_last_index is not None:

                five_latest = pd.Timestamp(five_last_index)

                five_age = max(
                    0.0,
                    (now - five_latest).total_seconds() / 86400,
                )

        except Exception:
            pass

    f1, f2, f3 = st.columns(3)

    with f1:
        kpi_card(
            "Daily demand data",
            f"{daily_age}" if daily_age is not None else "—",
            "days old",
            f"Latest: {latest_daily_date:%d %b %Y}"
            if latest_daily_date is not None else "Not available",
            freshness_accent(daily_age),
            "▤",
        )

    with f2:
        kpi_card(
            "Daily weather history",
            f"{weather_age}" if weather_age is not None else "—",
            "days old",
            f"Latest: {weather_latest:%d %b %Y}"
            if weather_latest is not None else "Not available",
            freshness_accent(weather_age),
            "☁",
        )

    with f3:
        kpi_card(
            "5-minute demand data",
            f"{five_age:,.0f}" if five_age is not None else "—",
            "days old",
            f"Latest: {five_latest:%d %b %Y}"
            if five_latest is not None else "Not available",
            freshness_accent(five_age),
            "◷",
        )

    section("Recent daily demand", "Latest 180 records")

    if not daily_actuals.empty:

        history_view = daily_actuals.tail(180)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=history_view["date"],
                y=history_view["peak_demand_met_mw"],
                name="Peak demand",
                mode="lines",
                line=dict(color=AMBER, width=2.2),
                fill="tozeroy",
                fillcolor="rgba(245,165,36,.08)",
            )
        )

        style_fig(fig, None, height=380)

        fig.update_yaxes(
            title_text="Peak demand (MW)",
            rangemode="normal",
        )

        st.plotly_chart(
            fig,
            **STRETCH,
        )

    else:
        st.info(
            "Daily demand history will appear here "
            "when the integrated dataset is available."
        )


# ============================================================================
# 6. FORECAST LAB
# ============================================================================

elif page == "Forecast Lab":

    forecast_mode = st.radio(
        "Forecasting mode",
        [
            "Daily hybrid",
            "Short-term curve",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )


    # ------------------------------------------------------------------------
    # A. DAILY HYBRID FORECASTING
    # ------------------------------------------------------------------------

    if forecast_mode == "Daily hybrid":

        section(
            "Daily peak demand and energy",
            "Separate peak and energy models",
        )

        if daily_actuals.empty:

            st.error(
                "Integrated daily demand dataset is not available. "
                "Check the file in data/."
            )

        else:

            latest_actual = latest_actual_date(daily_actuals).normalize()

            default_start = max(
                today,
                latest_actual + pd.Timedelta(days=1),
            )

            col_date, col_horizon = st.columns([1.2, 1])

            with col_date:

                forecast_start = st.date_input(
                    "Forecast start date",
                    value=default_start.date(),
                    min_value=(
                        latest_actual + pd.Timedelta(days=1)
                    ).date(),
                    key="daily_forecast_start",
                )

            with col_horizon:

                forecast_days = st.selectbox(
                    "Forecast horizon",
                    options=[1, 7, 30, 365],
                    format_func=lambda value: {
                        1: "1 day",
                        7: "7 days",
                        30: "30 days",
                        365: "365 days · 1 year",
                    }[value],
                    index=0,
                    key="daily_forecast_horizon",
                )

            st.info(
                f"Latest actual daily demand: {latest_actual:%d %b %Y}. "
                "Any missing dates before your forecast start are "
                "estimated as bridge dates, not treated as actual observations."
            )

            daily_weather_upload = None
            manual_overrides = None

            with st.expander(
                "Weather inputs and scenario settings",
                expanded=False,
            ):

                st.caption(
                    "The daily models use 17 raw weather fields (20 encoded inputs). "
                    "Upload a date-wise CSV with all 17 columns for a detailed "
                    "forecast. Alternatively, enter a weather scenario below; "
                    "unedited weather features retain the selected month's "
                    "historical baseline."
                )

                weather_file = st.file_uploader(
                    "Upload future daily weather CSV (optional)",
                    type=["csv"],
                    key="daily_future_weather_upload",
                    help=(
                        "Required columns: date plus all weather features "
                        "used by the daily model. See "
                        "utils/daily_forecasting.py for exact column names."
                    ),
                )

                if weather_file is not None:

                    try:

                        daily_weather_upload = pd.read_csv(
                            weather_file
                        )

                        required_weather = [
                            "date",
                            *DAILY_WEATHER_COLUMNS,
                        ]

                        missing_weather = [
                            c for c in required_weather
                            if c not in daily_weather_upload.columns
                        ]

                        if missing_weather:

                            st.error(
                                "Uploaded daily weather CSV is missing: "
                                + ", ".join(missing_weather)
                            )

                            daily_weather_upload = None

                        else:

                            st.success(
                                f"Loaded {len(daily_weather_upload):,} "
                                "date-wise weather rows."
                            )

                    except Exception as exc:

                        st.error(
                            f"Could not read weather CSV: {exc}"
                        )

                use_manual_weather = st.checkbox(
                    "Apply a manual weather scenario to the requested forecast dates",
                    value=False,
                    key="daily_manual_weather_toggle",
                )

                if use_manual_weather:

                    if int(forecast_days) > 30:

                        st.warning(
                            "One fixed weather scenario applied across "
                            f"{int(forecast_days)} days is unrealistic. "
                            "Prefer a date-wise weather CSV for long horizons."
                        )

                    try:

                        baseline = monthly_daily_weather_baseline(
                            forecast_start
                        )

                        st.caption(
                            "These values are scenario assumptions, not live "
                            "weather observations. The same scenario is applied "
                            "to each requested forecast date."
                        )

                        w1, w2, w3, w4 = st.columns(4)

                        with w1:

                            temp_mean = st.number_input(
                                "Mean temperature (°C)",
                                min_value=-10.0,
                                max_value=55.0,
                                value=float(baseline["temp_mean_c"]),
                                step=0.5,
                            )

                            humidity = st.number_input(
                                "Mean humidity (%)",
                                min_value=0.0,
                                max_value=100.0,
                                value=float(
                                    baseline["relative_humidity_mean_pct"]
                                ),
                                step=1.0,
                            )

                        with w2:

                            dew_point = st.number_input(
                                "Mean dew point (°C)",
                                min_value=-20.0,
                                max_value=40.0,
                                value=float(baseline["dew_point_mean_c"]),
                                step=0.5,
                            )

                            wind_speed = st.number_input(
                                "Wind speed (km/h)",
                                min_value=0.0,
                                max_value=150.0,
                                value=float(baseline["wind_speed_mean_kmh"]),
                                step=0.5,
                            )

                        with w3:

                            wind_direction = st.number_input(
                                "Wind direction (°)",
                                min_value=0.0,
                                max_value=360.0,
                                value=180.0,
                                step=5.0,
                            )

                            pressure = st.number_input(
                                "Surface pressure (hPa)",
                                min_value=850.0,
                                max_value=1100.0,
                                value=float(baseline["surface_pressure_mean_hpa"]),
                                step=0.5,
                            )

                        with w4:

                            precipitation = st.number_input(
                                "Precipitation (mm/day)",
                                min_value=0.0,
                                max_value=500.0,
                                value=float(baseline["precipitation_sum_mm"]),
                                step=1.0,
                            )

                            cloud_cover = st.number_input(
                                "Cloud cover (%)",
                                min_value=0.0,
                                max_value=100.0,
                                value=float(baseline["cloud_cover_mean_pct"]),
                                step=1.0,
                            )

                        solar_radiation = st.number_input(
                            "Solar radiation (Wh/m²/day)",
                            min_value=0.0,
                            max_value=6000.0,
                            value=float(
                                baseline["shortwave_radiation_sum_wh_m2"]
                            ),
                            step=25.0,
                        )

                        manual_overrides = build_daily_manual_overrides(
                            baseline,
                            temp_mean,
                            dew_point,
                            humidity,
                            wind_speed,
                            wind_direction,
                            pressure,
                            precipitation,
                            cloud_cover,
                            solar_radiation,
                        )

                    except Exception as exc:

                        st.error(
                            f"Could not prepare manual weather scenario: {exc}"
                        )


            invalidate('daily', [str(forecast_start), forecast_days, manual_overrides,
                weather_file.getvalue() if weather_file is not None else None])
            st.caption("Uploaded naive dates/times are interpreted as Asia/Kolkata (IST). Daily outputs are planning scenarios; bridge demand is estimated, not observed.")

            if st.button(
                "Generate daily forecast",
                type="primary",
                **STRETCH,
                key="generate_daily_forecast",
            ):

                missing_models = [
                    name
                    for name, path in [
                        ("daily peak model", DAILY_PEAK_MODEL),
                        ("daily energy model", DAILY_ENERGY_MODEL),
                    ]
                    if not path.exists()
                ]

                if missing_models:

                    st.error(
                        "Missing required files: "
                        + ", ".join(missing_models)
                    )

                else:

                    try:

                        with st.spinner(
                            "Generating daily peak and energy predictions..."
                        ):

                            if weather_file is not None and daily_weather_upload is None:
                                raise ValueError("Correct the uploaded daily weather CSV before forecasting.")
                            result, latest_actual_from_engine = forecast_daily(
                                str(forecast_start),
                                int(forecast_days),
                                weather_overrides=manual_overrides,
                                future_weather_df=daily_weather_upload,
                            )

                        result["date"] = pd.to_datetime(
                            result["date"],
                            errors="coerce",
                        )

                        result = result.loc[
                            result["date"] >= pd.Timestamp(forecast_start)
                        ].copy()

                        result = result.head(
                            int(forecast_days)
                        ).reset_index(drop=True)

                        if len(result) != int(forecast_days):

                            raise ValueError(
                                f"The engine returned {len(result)} "
                                f"forecast rows; {forecast_days} were requested."
                            )

                        st.session_state["daily_forecast_result"] = result

                        st.session_state[
                            "daily_forecast_start_saved"
                        ] = str(forecast_start)

                        st.session_state[
                            "daily_forecast_days_saved"
                        ] = int(forecast_days)

                        st.session_state[
                            "daily_forecast_latest_actual"
                        ] = str(
                            pd.Timestamp(
                                latest_actual_from_engine
                            ).date()
                        )

                        st.success(
                            "Daily forecast generated."
                        )

                    except Exception as exc:

                        st.error(
                            f"Daily forecast failed: {exc}"
                        )


            saved_result = st.session_state.get(
                "daily_forecast_result"
            )

            same_request = (
                saved_result is not None
                and st.session_state.get(
                    "daily_forecast_start_saved"
                ) == str(forecast_start)
                and st.session_state.get(
                    "daily_forecast_days_saved"
                ) == int(forecast_days)
            )

            if same_request:

                result = saved_result.copy()

                peak = pd.to_numeric(
                    result["predicted_peak_demand_mw"],
                    errors="coerce",
                )

                energy = pd.to_numeric(
                    result["predicted_daily_energy_mu"],
                    errors="coerce",
                )

                n_days = len(result)

                section("Forecast results")

                if n_days == 1:

                    row_date = pd.Timestamp(result["date"].iloc[0])

                    p = float(peak.iloc[0])
                    e = float(energy.iloc[0])

                    load_factor = (
                        e * 1000 / (p * 24) * 100
                        if p > 0 else 0.0
                    )

                    k1, k2, k3 = st.columns(3)

                    with k1:
                        kpi_card(
                            "Predicted peak demand",
                            f"{p:,.0f}",
                            "MW",
                            f"{row_date:%A, %d %b %Y}",
                            AMBER,
                            "⚡",
                        )

                    with k2:
                        kpi_card(
                            "Predicted energy",
                            f"{e:,.1f}",
                            "MU",
                            "Total for the day",
                            SKY,
                            "◎",
                        )

                    with k3:
                        kpi_card(
                            "Implied load factor",
                            f"{load_factor:,.0f}",
                            "%",
                            "Average load ÷ peak load",
                            VIOLET,
                            "◐",
                        )

                else:

                    peak_day = pd.Timestamp(
                        result.loc[peak.idxmax(), "date"]
                    )

                    k1, k2, k3, k4 = st.columns(4)

                    with k1:
                        kpi_card(
                            "Average daily peak",
                            f"{peak.mean():,.0f}",
                            "MW",
                            f"Over {n_days} days",
                            AMBER,
                            "⚡",
                        )

                    with k2:
                        kpi_card(
                            "Highest peak",
                            f"{peak.max():,.0f}",
                            "MW",
                            f"On {peak_day:%d %b %Y}",
                            ORANGE,
                            "▲",
                        )

                    with k3:
                        kpi_card(
                            "Average daily energy",
                            f"{energy.mean():,.1f}",
                            "MU",
                            "Per day",
                            SKY,
                            "◎",
                        )

                    with k4:
                        kpi_card(
                            "Total energy",
                            f"{energy.sum():,.0f}",
                            "MU",
                            f"Over {n_days} days",
                            VIOLET,
                            "Σ",
                        )

                st.markdown(
                    "<div style='height:14px'></div>",
                    unsafe_allow_html=True,
                )

                actual_for_chart = (
                    daily_actuals
                    if not daily_actuals.empty
                    else pd.DataFrame()
                )

                tab_charts, tab_table = st.tabs(
                    ["Charts", "Table"]
                )

                with tab_charts:

                    c_peak, c_energy = st.columns(2)

                    with c_peak:

                        st.plotly_chart(
                            make_demand_chart(
                                actual_for_chart,
                                result,
                                "peak_demand_met_mw",
                                "predicted_peak_demand_mw",
                                "Daily peak demand",
                                "MW",
                            ),
                            **STRETCH,
                        )

                    with c_energy:

                        st.plotly_chart(
                            make_demand_chart(
                                actual_for_chart,
                                result,
                                "energy_met_mu",
                                "predicted_daily_energy_mu",
                                "Daily energy consumption",
                                "MU",
                            ),
                            **STRETCH,
                        )

                with tab_table:

                    display_columns = [
                        c for c in [
                            "date",
                            "predicted_peak_demand_mw",
                            "predicted_daily_energy_mu",
                            "forecast_stage",
                            "weather_source",
                            "recursive",
                            "peak_bridge_days",
                            "energy_bridge_days",
                            "latest_actual_peak",
                            "latest_actual_energy",
                        ]
                        if c in result.columns
                    ]

                    render_dataframe(
                        result[display_columns].rename(
                            columns={
                                "date": "Date",
                                "predicted_peak_demand_mw": "Predicted peak (MW)",
                                "predicted_daily_energy_mu": "Predicted energy (MU)",
                                "forecast_stage": "Forecast stage",
                                "weather_source": "Weather source",
                                "recursive": "Recursive estimate",
                            }
                        ),
                        **STRETCH,
                        hide_index=True,
                        column_config={
                            "Date": st.column_config.DateColumn(
                                format="DD MMM YYYY"
                            ),
                            "Predicted peak (MW)": st.column_config.NumberColumn(
                                format="%.0f"
                            ),
                            "Predicted energy (MU)": st.column_config.NumberColumn(
                                format="%.2f"
                            ),
                        },
                    )

                    if "weather_source" in result.columns:

                        st.caption(
                            "Weather source: "
                            + ", ".join(
                                f"{k} ({v} days)"
                                for k, v in (
                                    result["weather_source"]
                                    .value_counts()
                                    .items()
                                )
                            )
                        )

                st.download_button(
                    "Download daily forecast CSV",
                    data=result.to_csv(
                        index=False,
                        date_format="%Y-%m-%d",
                    ).encode("utf-8"),
                    file_name=(
                        f"delhigrid_daily_forecast_{forecast_days}_days.csv"
                    ),
                    mime="text/csv",
                )


    # ------------------------------------------------------------------------
    # B. SHORT-TERM RECURSIVE FORECASTING
    # ------------------------------------------------------------------------

    else:

        section(
            "Short-term 5-minute and hourly curve",
            "Recursive forecasting bundles",
        )

        st.info(
            "This preserves the existing recursive forecasting bundles. "
            "It can produce 12 five-minute points for the next hour, "
            "24 hourly points for the next day, or 168 hourly points "
            "for the next seven days."
        )

        choice_map = {
            "Next 1 hour · 5-minute steps": ("5min", 12),
            "Next 24 hours · hourly curve": ("h", 24),
            "Next 7 days · hourly curve": ("h", 168),
        }

        curve_col, file_col = st.columns([1, 2])

        with curve_col:

            curve_choice = st.selectbox(
                "Forecast horizon",
                list(choice_map.keys()),
                key="curve_horizon",
            )

            curve_freq, curve_periods = choice_map[curve_choice]

        with file_col:

            curve_upload = st.file_uploader(
                "Upload recent 5-minute demand history CSV",
                type=["csv"],
                key="curve_recent_history_upload",
                help=(
                    "Required columns: datetime and Power demand (or demand). "
                    "Include continuous 5-minute observations through "
                    "the latest available time."
                ),
            )

        curve_weather_upload = st.file_uploader(
            "Upload future weather CSV (optional)",
            type=["csv"],
            key="curve_future_weather_upload",
            help=(
                "Use datetime plus weather columns such as "
                "temp, dwpt, rhum, wdir, wspd and pres."
            ),
        )

        curve_base = None
        curve_source = None

        if curve_upload is not None:

            try:

                curve_base, _ = read_demand_csv(curve_upload)
                curve_source = "Uploaded recent demand history"

            except Exception as exc:

                st.error(
                    f"Could not read uploaded demand history: {exc}"
                )

        else:

            curve_file = find_five_minute_file()

            if curve_file is not None:

                try:

                    curve_base, _ = load_five_minute_file(
                        str(curve_file)
                    )

                    curve_source = curve_file.name

                except Exception as exc:

                    st.error(
                        f"Could not read local demand history: {exc}"
                    )

        curve_model_path = (
            CURVE_5MIN_MODEL
            if curve_freq == "5min"
            else CURVE_HOURLY_MODEL
        )

        if curve_base is None:

            st.warning(
                "Upload recent 5-minute demand history "
                "or place the original file in data/."
            )

        elif not curve_model_path.exists():

            st.error(
                f"Required forecasting bundle is missing: {curve_model_path.name}. "
                "This original intraday workflow requires that trained bundle; the supplied "
                "NeuralGrid next-calendar-day JSON model is not interchangeable. Place the "
                "original trusted bundle in models/."
            )

        else:

            latest_curve_time = curve_base["demand"].last_valid_index()

            curve_age_hours = (
                max(
                    0.0,
                    (
                        now - pd.Timestamp(latest_curve_time)
                    ).total_seconds() / 3600,
                )
                if latest_curve_time is not None
                else np.inf
            )

            q1, q2, q3 = st.columns(3)

            with q1:
                kpi_card(
                    "Latest observation",
                    pd.Timestamp(latest_curve_time).strftime("%d %b %H:%M")
                    if latest_curve_time is not None
                    else "—",
                    "",
                    pd.Timestamp(latest_curve_time).strftime("%Y")
                    if latest_curve_time is not None
                    else "",
                    SKY,
                    "◷",
                )

            with q2:
                kpi_card(
                    "History age",
                    f"{curve_age_hours:,.1f}"
                    if np.isfinite(curve_age_hours)
                    else "—",
                    "hours",
                    "Time since latest observation",
                    GREEN if curve_age_hours <= 24 else RED,
                    "⏱",
                )

            with q3:
                kpi_card(
                    "Source",
                    "Upload"
                    if curve_upload is not None
                    else "Local",
                    "",
                    curve_source or "",
                    AMBER,
                    "▤",
                )

            if curve_age_hours > 24 * 7:

                st.error(
                    f"The demand history is {curve_age_hours / 24:,.0f} days old. "
                    "Short-term forecasts need continuous 5-minute data from the "
                    "last 7 days. Upload a recent demand CSV above "
                    "(columns: datetime and Power demand) to continue."
                )

            else:

                manual_curve_weather = st.checkbox(
                    "Enter a manual weather scenario instead of uploading future weather",
                    value=False,
                    key="curve_manual_weather_toggle",
                )

                curve_manual_values = None

                if (
                    manual_curve_weather
                    and curve_weather_upload is None
                ):

                    with st.expander(
                        "Future weather inputs",
                        expanded=True,
                    ):

                        recent_weather = curve_base.iloc[-1]

                        medians_fallback = {
                            "temp": 27.0,
                            "dwpt": 15.2,
                            "rhum": 67.0,
                            "wdir": 130.0,
                            "wspd": 7.6,
                            "pres": 1008.0,
                        }

                        def curve_default(name):

                            value = recent_weather.get(
                                name,
                                np.nan,
                            )

                            return (
                                float(value)
                                if pd.notna(value)
                                else medians_fallback[name]
                            )

                        cw1, cw2, cw3 = st.columns(3)

                        with cw1:

                            ct = st.number_input(
                                "Temperature (°C)",
                                -30.0,
                                60.0,
                                curve_default("temp"),
                                0.5,
                                key="curve_temp",
                            )

                            cr = st.number_input(
                                "Humidity (%)",
                                0.0,
                                100.0,
                                float(
                                    np.clip(
                                        curve_default("rhum"),
                                        0,
                                        100,
                                    )
                                ),
                                1.0,
                                key="curve_rhum",
                            )

                        with cw2:

                            cd = st.number_input(
                                "Dew point (°C)",
                                -40.0,
                                45.0,
                                curve_default("dwpt"),
                                0.5,
                                key="curve_dwpt",
                            )

                            cdir = st.number_input(
                                "Wind direction (°)",
                                0.0,
                                360.0,
                                float(
                                    np.clip(
                                        curve_default("wdir"),
                                        0,
                                        360,
                                    )
                                ),
                                5.0,
                                key="curve_wdir",
                            )

                        with cw3:

                            cs = st.number_input(
                                "Wind speed (km/h)",
                                0.0,
                                200.0,
                                float(
                                    np.clip(
                                        curve_default("wspd"),
                                        0,
                                        200,
                                    )
                                ),
                                0.5,
                                key="curve_wspd",
                            )

                            cp = st.number_input(
                                "Pressure (hPa)",
                                800.0,
                                1100.0,
                                float(
                                    np.clip(
                                        curve_default("pres"),
                                        800,
                                        1100,
                                    )
                                ),
                                0.5,
                                key="curve_pres",
                            )

                        curve_manual_values = {
                            "temp": ct,
                            "dwpt": cd,
                            "rhum": cr,
                            "wdir": cdir,
                            "wspd": cs,
                            "pres": cp,
                        }

                invalidate('curve', [curve_choice, manual_curve_weather, curve_manual_values,
                    curve_upload.getvalue() if curve_upload is not None else None,
                    curve_weather_upload.getvalue() if curve_weather_upload is not None else None])
                st.caption("Uploaded naive timestamps are interpreted as Asia/Kolkata (IST). Weather inputs are scenarios unless their issuance availability has been independently verified.")
                if st.button(
                    "Generate short-term curve",
                    type="primary",
                    **STRETCH,
                    key="generate_curve",
                ):

                    try:

                        with st.spinner(
                            "Preparing recent history and generating recursive forecast..."
                        ):

                            curve_bundle = load_bundle(
                                curve_model_path
                            )

                            curve_history = resample_for_frequency(
                                curve_base,
                                curve_freq,
                            )

                            curve_history = curve_history.loc[
                                curve_history.index < now.floor(curve_freq)
                            ]

                            missing_positions = np.flatnonzero(
                                curve_history["demand"].isna().to_numpy()
                            )

                            if len(missing_positions):

                                curve_history = curve_history.iloc[
                                    missing_positions[-1] + 1:
                                ]

                            min_history = (
                                max(
                                    max(curve_bundle["lags"]),
                                    max(curve_bundle["windows"]),
                                )
                                + 5
                            )

                            if len(curve_history) < min_history:

                                raise ValueError(
                                    f"Not enough continuous demand history. "
                                    f"Need at least {min_history:,} "
                                    f"{curve_freq} records after the latest gap."
                                )

                            if curve_history.empty:

                                raise ValueError(
                                    "No complete observations are available "
                                    "at this frequency."
                                )

                            next_point = (
                                curve_history.index[-1]
                                + pd.tseries.frequencies.to_offset(curve_freq)
                            )

                            curve_start = max(
                                now.ceil(curve_freq),
                                next_point,
                            )

                            future_weather = None

                            if curve_weather_upload is not None:

                                future_weather = pd.read_csv(
                                    curve_weather_upload
                                )

                            elif curve_manual_values is not None:

                                bridge_steps = max(
                                    0,
                                    len(
                                        pd.date_range(
                                            next_point,
                                            curve_start,
                                            freq=curve_freq,
                                        )
                                    ) - 1,
                                )

                                manual_index = pd.date_range(
                                    next_point,
                                    periods=bridge_steps + curve_periods,
                                    freq=curve_freq,
                                )

                                future_weather = pd.DataFrame(
                                    {
                                        "datetime": manual_index,
                                        **{
                                            k: [v] * len(manual_index)
                                            for k, v in curve_manual_values.items()
                                        },
                                    }
                                )

                            curve_result = forecast_recursive(
                                curve_bundle,
                                curve_history,
                                int(curve_periods),
                                future_weather=future_weather,
                                start=curve_start,
                            )

                        st.session_state[
                            "curve_forecast_result"
                        ] = curve_result

                        st.session_state[
                            "curve_forecast_choice"
                        ] = curve_choice

                        st.success(
                            "Short-term forecast generated."
                        )

                    except Exception as exc:

                        st.error(
                            f"Short-term forecast failed: {exc}"
                        )


                saved_curve = st.session_state.get(
                    "curve_forecast_result"
                )

                if (
                    saved_curve is not None
                    and st.session_state.get(
                        "curve_forecast_choice"
                    ) == curve_choice
                ):

                    section("Recursive forecast result", curve_choice)

                    plot_data = saved_curve.reset_index()

                    if "index" in plot_data.columns:
                        plot_data = plot_data.rename(
                            columns={"index": "datetime"}
                        )

                    if "datetime" not in plot_data.columns:
                        plot_data = plot_data.rename(
                            columns={
                                plot_data.columns[0]: "datetime"
                            }
                        )

                    m1, m2, m3 = st.columns(3)

                    with m1:
                        kpi_card(
                            "First prediction",
                            f"{saved_curve['predicted_demand'].iloc[0]:,.0f}",
                            "MW",
                            "Start of the curve",
                            SKY,
                            "▶",
                        )

                    with m2:
                        kpi_card(
                            "Maximum prediction",
                            f"{saved_curve['predicted_demand'].max():,.0f}",
                            "MW",
                            "Peak of the curve",
                            ORANGE,
                            "▲",
                        )

                    with m3:
                        kpi_card(
                            "Average prediction",
                            f"{saved_curve['predicted_demand'].mean():,.0f}",
                            "MW",
                            "Mean over the horizon",
                            AMBER,
                            "≈",
                        )

                    st.markdown(
                        "<div style='height:14px'></div>",
                        unsafe_allow_html=True,
                    )

                    curve_fig = go.Figure()

                    curve_fig.add_trace(
                        go.Scatter(
                            x=plot_data["datetime"],
                            y=plot_data["predicted_demand"],
                            name="Predicted demand",
                            mode=(
                                "lines+markers"
                                if len(plot_data) <= 30
                                else "lines"
                            ),
                            line=dict(color=AMBER, width=2.6),
                            marker=dict(size=6, color=AMBER),
                            fill="tozeroy",
                            fillcolor="rgba(245,165,36,.07)",
                        )
                    )

                    style_fig(curve_fig, None, height=380)

                    curve_fig.update_yaxes(title_text="Predicted demand (MW)")

                    st.plotly_chart(
                        curve_fig,
                        **STRETCH,
                    )

                    render_dataframe(
                        saved_curve,
                        **STRETCH,
                    )

                    st.download_button(
                        "Download short-term forecast CSV",
                        data=saved_curve.to_csv(
                            index_label="datetime"
                        ).encode("utf-8"),
                        file_name="delhigrid_short_term_forecast.csv",
                        mime="text/csv",
                    )


# ============================================================================
# 7. FESTIVAL CALENDAR
# ============================================================================

elif page == "Festival Calendar":

    custom_festivals = tuple(st.session_state.get("custom_festivals", []))

    calendar_df = load_festival_calendar(custom_festivals)

    impact_df = (
        festival_impact(daily_actuals, calendar_df)
        if not daily_actuals.empty
        else pd.DataFrame()
    )

    summary_df = summarize_festival_impact(impact_df)

    upcoming = calendar_df[
        (calendar_df["date"] >= today)
        & (calendar_df["date"] <= today + pd.Timedelta(days=400))
    ].reset_index(drop=True)

    tab_forecast, tab_impact, tab_calendar = st.tabs(
        ["Festival forecast", "Historical impact", "Calendar"]
    )


    # ------------------------------------------------------------------------
    # A. FESTIVAL FORECAST
    # ------------------------------------------------------------------------

    with tab_forecast:

        if daily_actuals.empty:

            st.error(
                "Integrated daily demand dataset is not available. "
                "Check the file in data/."
            )

        elif upcoming.empty:

            st.info(
                "No upcoming festivals in the next 400 days. "
                "Add one in the Calendar tab."
            )

        else:

            latest_actual = latest_actual_date(daily_actuals).normalize()

            pick_col, window_col = st.columns([2, 1])

            with pick_col:

                pick = st.selectbox(
                    "Festival",
                    list(range(len(upcoming))),
                    format_func=lambda i: (
                        f"{upcoming.at[i, 'date']:%a, %d %b %Y}  ·  "
                        f"{upcoming.at[i, 'festival']}"
                    ),
                )

            with window_col:

                window_days = st.slider(
                    "Days shown either side",
                    1,
                    7,
                    3,
                    key="festival_window",
                )

            fest = upcoming.loc[pick]
            fest_date = pd.Timestamp(fest["date"])
            fest_name = str(fest["festival"])
            days_away = int((fest_date - today).days)

            typical = None

            if not summary_df.empty:

                match = summary_df[summary_df["festival"] == fest_name]

                if not match.empty:
                    typical = match.iloc[0]

            k1, k2, k3 = st.columns(3)

            with k1:
                kpi_card(
                    "Festival",
                    f"{fest_date:%d %b}",
                    f"{fest_date:%Y}",
                    f"{fest_name} · {fest_date:%A}",
                    ORANGE,
                    "✦",
                )

            with k2:
                kpi_card(
                    "Days away",
                    f"{days_away}",
                    "days",
                    "From today (Delhi time)",
                    SKY,
                    "◷",
                )

            with k3:
                if typical is not None:
                    kpi_card(
                        "Typical peak effect",
                        f"{typical['peak_effect_pct']:+.1f}",
                        "%",
                        f"Average of {int(typical['years'])} past occurrence(s)",
                        GREEN if typical["peak_effect_pct"] >= 0 else RED,
                        "▲" if typical["peak_effect_pct"] >= 0 else "▼",
                    )
                else:
                    kpi_card(
                        "Typical peak effect",
                        "—",
                        "",
                        "No past occurrences in the dataset",
                        "#64748B",
                        "▲",
                    )

            if days_away > 60:

                st.info(
                    "This festival is more than 60 days away. Far-ahead "
                    "forecasts rely on recursive estimates and typical "
                    "weather, so treat them as indicative."
                )

            st.caption(
                "The forecast uses the daily engine's default weather "
                "assumptions. For a specific weather scenario, use the "
                "Forecast Lab."
            )

            invalidate('festival', [str(fest_date), window_days, tuple(st.session_state.get('custom_festivals', []))])
            st.caption("Saved XGBoost daily models with monthly weather scenarios; missing history is estimated recursively. Historical festival effects are a separate comparison, not a model input.")
            if st.button(
                "Generate festival forecast",
                type="primary",
                **STRETCH,
                key="generate_festival_forecast",
            ):

                missing_models = [
                    name
                    for name, path in [
                        ("daily peak model", DAILY_PEAK_MODEL),
                        ("daily energy model", DAILY_ENERGY_MODEL),
                    ]
                    if not path.exists()
                ]

                if missing_models:

                    st.error(
                        "Missing required files: "
                        + ", ".join(missing_models)
                    )

                else:

                    try:

                        with st.spinner(
                            "Forecasting the festival window..."
                        ):

                            window_start = max(
                                fest_date - pd.Timedelta(days=window_days),
                                latest_actual + pd.Timedelta(days=1),
                            )

                            window_end = fest_date + pd.Timedelta(
                                days=window_days
                            )

                            n_days = int((window_end - window_start).days) + 1

                            festival_result, _ = forecast_daily(
                                str(window_start.date()),
                                n_days,
                                weather_overrides=None,
                                future_weather_df=None,
                            )

                        festival_result["date"] = pd.to_datetime(
                            festival_result["date"],
                            errors="coerce",
                        )

                        festival_result = (
                            festival_result.loc[
                                festival_result["date"] >= window_start
                            ]
                            .head(n_days)
                            .reset_index(drop=True)
                        )

                        if festival_result.empty:
                            raise ValueError(
                                "The engine returned no forecast rows."
                            )

                        st.session_state["festival_forecast"] = {
                            "key": (
                                str(fest_date.date()),
                                fest_name,
                                int(window_days),
                            ),
                            "result": festival_result,
                        }

                        st.success("Festival forecast generated.")

                    except Exception as exc:

                        st.error(f"Festival forecast failed: {exc}")

            saved_festival = st.session_state.get("festival_forecast")

            if (
                saved_festival
                and saved_festival["key"]
                == (str(fest_date.date()), fest_name, int(window_days))
            ):

                festival_result = saved_festival["result"]

                peak_column = "predicted_peak_demand_mw"
                energy_column = "predicted_daily_energy_mu"

                section("Forecast around the festival", fest_name)

                day_row = festival_result[
                    festival_result["date"] == fest_date
                ]

                if day_row.empty:

                    st.warning(
                        "The forecast window does not include the festival date."
                    )

                else:

                    p = float(day_row[peak_column].iloc[0])
                    e = float(day_row[energy_column].iloc[0])

                    others = festival_result.loc[
                        festival_result["date"] != fest_date,
                        peak_column,
                    ]

                    others_mean = (
                        float(others.mean()) if not others.empty else None
                    )

                    delta_text = (
                        f"{(p / others_mean - 1) * 100:+.1f}% vs surrounding "
                        f"forecast days"
                        if others_mean
                        else "No surrounding days in the window"
                    )

                    cross_check = None

                    if (
                        typical is not None
                        and others_mean is not None
                        and pd.notna(typical["peak_effect_pct"])
                    ):
                        cross_check = others_mean * (
                            1 + typical["peak_effect_pct"] / 100
                        )

                    r1, r2, r3 = st.columns(3)

                    with r1:
                        kpi_card(
                            "Model forecast peak",
                            f"{p:,.0f}",
                            "MW",
                            delta_text,
                            AMBER,
                            "⚡",
                        )

                    with r2:
                        kpi_card(
                            "Model forecast energy",
                            f"{e:,.1f}",
                            "MU",
                            "Total for the festival day",
                            SKY,
                            "◎",
                        )

                    with r3:
                        if cross_check is not None:
                            kpi_card(
                                "Historical-profile estimate",
                                f"{cross_check:,.0f}",
                                "MW",
                                "Surrounding-day forecast × typical effect",
                                VIOLET,
                                "≈",
                            )
                        else:
                            kpi_card(
                                "Historical-profile estimate",
                                "—",
                                "",
                                "Needs past occurrences of this festival",
                                "#64748B",
                                "≈",
                            )

                    st.caption(
                        "The two peak figures are independent views of the "
                        "same day: the model forecast, and the surrounding "
                        "forecast days scaled by the festival's measured "
                        "historical effect. A large gap suggests the model "
                        "may not capture this festival."
                    )

                st.markdown(
                    "<div style='height:10px'></div>",
                    unsafe_allow_html=True,
                )

                chart_peak, chart_energy = st.columns(2)

                with chart_peak:

                    st.plotly_chart(
                        festival_window_chart(
                            festival_result,
                            fest_date,
                            fest_name,
                            peak_column,
                            "Daily peak demand",
                            "MW",
                        ),
                        **STRETCH,
                    )

                with chart_energy:

                    st.plotly_chart(
                        festival_window_chart(
                            festival_result,
                            fest_date,
                            fest_name,
                            energy_column,
                            "Daily energy consumption",
                            "MU",
                        ),
                        **STRETCH,
                    )

                with st.expander("Forecast table"):

                    table_columns = [
                        c for c in [
                            "date",
                            peak_column,
                            energy_column,
                            "forecast_stage",
                            "weather_source",
                        ]
                        if c in festival_result.columns
                    ]

                    render_dataframe(
                        festival_result[table_columns].rename(
                            columns={
                                "date": "Date",
                                peak_column: "Predicted peak (MW)",
                                energy_column: "Predicted energy (MU)",
                                "forecast_stage": "Forecast stage",
                                "weather_source": "Weather source",
                            }
                        ),
                        **STRETCH,
                        hide_index=True,
                        column_config={
                            "Date": st.column_config.DateColumn(
                                format="DD MMM YYYY"
                            ),
                            "Predicted peak (MW)": st.column_config.NumberColumn(
                                format="%.0f"
                            ),
                            "Predicted energy (MU)": st.column_config.NumberColumn(
                                format="%.2f"
                            ),
                        },
                    )

                st.download_button(
                    "Download festival forecast CSV",
                    data=festival_result.to_csv(
                        index=False,
                        date_format="%Y-%m-%d",
                    ).encode("utf-8"),
                    file_name=(
                        f"delhigrid_{fest_name.lower().replace(' ', '_')}"
                        f"_{fest_date:%Y}_forecast.csv"
                    ),
                    mime="text/csv",
                )


    # ------------------------------------------------------------------------
    # B. HISTORICAL IMPACT
    # ------------------------------------------------------------------------

    with tab_impact:

        if impact_df.empty or summary_df.empty:

            st.info(
                "No festival dates overlap with the daily dataset, so "
                "historical effects cannot be measured yet."
            )

        else:

            best = summary_df.iloc[0]
            worst = summary_df.iloc[-1]

            h1, h2, h3 = st.columns(3)

            with h1:
                kpi_card(
                    "Festivals analysed",
                    f"{len(summary_df)}",
                    "",
                    f"{len(impact_df)} occurrences in the dataset",
                    AMBER,
                    "✦",
                )

            with h2:
                kpi_card(
                    "Highest-demand festival",
                    f"{best['peak_effect_pct']:+.1f}",
                    "%",
                    f"{best['festival']} · average peak effect",
                    GREEN if best["peak_effect_pct"] >= 0 else RED,
                    "▲",
                )

            with h3:
                kpi_card(
                    "Lowest-demand festival",
                    f"{worst['peak_effect_pct']:+.1f}",
                    "%",
                    f"{worst['festival']} · average peak effect",
                    GREEN if worst["peak_effect_pct"] >= 0 else RED,
                    "▼",
                )

            section(
                "Average peak-demand effect by festival",
                "Festival day vs normal days around it",
            )

            st.plotly_chart(
                festival_impact_chart(summary_df),
                **STRETCH,
            )

            st.caption(
                "Effect = festival-day peak compared with the median of "
                "normal days within 10 days either side, using the same day "
                "type (weekday or weekend). Negative values mean demand was "
                "lower than normal, which is common when offices, markets "
                "and industry close."
            )

            section("Every occurrence", "Measured from your daily dataset")

            occurrences = impact_df.sort_values(
                "date", ascending=False
            ).rename(
                columns={
                    "date": "Date",
                    "festival": "Festival",
                    "year": "Year",
                    "actual_peak_mw": "Actual peak (MW)",
                    "baseline_peak_mw": "Normal-day peak (MW)",
                    "peak_effect_pct": "Peak effect (%)",
                    "actual_energy_mu": "Actual energy (MU)",
                    "baseline_energy_mu": "Normal-day energy (MU)",
                    "energy_effect_pct": "Energy effect (%)",
                }
            )

            render_dataframe(
                occurrences,
                **STRETCH,
                hide_index=True,
                column_config={
                    "Date": st.column_config.DateColumn(format="DD MMM YYYY"),
                    "Year": st.column_config.NumberColumn(format="%d"),
                    "Actual peak (MW)": st.column_config.NumberColumn(format="%.0f"),
                    "Normal-day peak (MW)": st.column_config.NumberColumn(format="%.0f"),
                    "Peak effect (%)": st.column_config.NumberColumn(format="%+.1f"),
                    "Actual energy (MU)": st.column_config.NumberColumn(format="%.1f"),
                    "Normal-day energy (MU)": st.column_config.NumberColumn(format="%.1f"),
                    "Energy effect (%)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )

            st.download_button(
                "Download festival impact CSV",
                data=impact_df.to_csv(
                    index=False,
                    date_format="%Y-%m-%d",
                ).encode("utf-8"),
                file_name="delhigrid_festival_impact.csv",
                mime="text/csv",
            )


    # ------------------------------------------------------------------------
    # C. CALENDAR
    # ------------------------------------------------------------------------

    with tab_calendar:

        section("Upcoming festivals", "Next 400 days")

        if upcoming.empty:

            st.info("No upcoming festivals in the next 400 days.")

        else:

            calendar_view = upcoming.copy()

            if not summary_df.empty:

                calendar_view = calendar_view.merge(
                    summary_df[["festival", "peak_effect_pct", "years"]],
                    on="festival",
                    how="left",
                )

            else:

                calendar_view["peak_effect_pct"] = np.nan
                calendar_view["years"] = np.nan

            calendar_view["days_away"] = (
                calendar_view["date"] - today
            ).dt.days

            calendar_view = calendar_view[
                [
                    "date",
                    "festival",
                    "category",
                    "days_away",
                    "peak_effect_pct",
                    "years",
                ]
            ].rename(
                columns={
                    "date": "Date",
                    "festival": "Festival",
                    "category": "Category",
                    "days_away": "Days away",
                    "peak_effect_pct": "Typical peak effect (%)",
                    "years": "Past occurrences",
                }
            )

            render_dataframe(
                calendar_view,
                **STRETCH,
                hide_index=True,
                column_config={
                    "Date": st.column_config.DateColumn(format="ddd, DD MMM YYYY"),
                    "Days away": st.column_config.NumberColumn(format="%d"),
                    "Typical peak effect (%)": st.column_config.NumberColumn(format="%+.1f"),
                    "Past occurrences": st.column_config.NumberColumn(format="%d"),
                },
            )

            st.download_button(
                "Download upcoming festivals CSV",
                data=calendar_view.to_csv(
                    index=False,
                    date_format="%Y-%m-%d",
                ).encode("utf-8"),
                file_name="delhigrid_upcoming_festivals.csv",
                mime="text/csv",
            )

        with st.expander("Add a custom festival or event"):

            add_date_col, add_name_col = st.columns(2)

            with add_date_col:

                custom_date = st.date_input(
                    "Date",
                    value=(today + pd.Timedelta(days=30)).date(),
                    key="custom_festival_date",
                )

            with add_name_col:

                custom_name = st.text_input(
                    "Name",
                    key="custom_festival_name",
                )

            if st.button("Add to calendar", key="add_custom_festival"):

                if custom_name.strip():

                    st.session_state.setdefault(
                        "custom_festivals", []
                    ).append((str(custom_date), custom_name.strip()))

                    st.rerun()

                else:

                    st.warning("Enter a name for the festival or event.")

            if custom_festivals:

                st.caption(
                    "Custom entries this session: "
                    + ", ".join(f"{n} ({d})" for d, n in custom_festivals)
                )

                if st.button("Clear custom entries", key="clear_custom_festivals"):

                    st.session_state["custom_festivals"] = []

                    st.rerun()

        st.caption(
            "Lunar festival dates shift every year and can differ by region "
            "or by a day. Verify them against an official calendar. To add or "
            "correct dates permanently, create data/festival_calendar.csv "
            "with the columns: date, festival, category (category optional)."
        )


# ============================================================================
# 7B. WEATHER IMPACT
# ============================================================================

elif page == "Weather Impact":

    WEATHER_FACTORS = {
        "temp_mean_c": "Temperature (°C)",
        "dew_point_mean_c": "Dew point (°C)",
        "relative_humidity_mean_pct": "Humidity (%)",
        "wind_speed_mean_kmh": "Wind speed (km/h)",
        "surface_pressure_mean_hpa": "Pressure (hPa)",
        "precipitation_sum_mm": "Rainfall (mm/day)",
        "cloud_cover_mean_pct": "Cloud cover (%)",
        "shortwave_radiation_sum_wh_m2": "Solar radiation (Wh/m²/day)",
    }

    weather_all = load_daily_weather_history()

    if daily_actuals.empty or weather_all.empty:

        st.error("Daily demand or weather data not found. Check the files in data/.")

    else:

        measure = st.radio(
            "Demand measure",
            ["Peak demand", "Daily energy"],
            horizontal=True,
            label_visibility="collapsed",
            key="impact_measure",
        )

        if measure == "Peak demand":
            target, unit = "peak_demand_met_mw", "MW"
        else:
            target, unit = "energy_met_mu", "MU"

        factor_columns = [c for c in WEATHER_FACTORS if c in weather_all.columns]

        joined = daily_actuals[["date", target]].merge(
            weather_all[["date"] + factor_columns],
            on="date",
            how="inner",
        )

        if len(joined) < 50 or not factor_columns:

            st.info("Not enough matching weather and demand days to show a relation.")

        else:

            # ---- Chart 1: strength of relation for every factor ----

            corr_values = {
                WEATHER_FACTORS[c]: float(joined[c].corr(joined[target]))
                for c in factor_columns
            }

            corr_series = pd.Series(corr_values).dropna()
            corr_series = corr_series.reindex(corr_series.abs().sort_values().index)

            section("Which factors matter most")

            bar = go.Figure(
                go.Bar(
                    x=corr_series.values,
                    y=corr_series.index,
                    orientation="h",
                    marker_color=[GREEN if v >= 0 else RED for v in corr_series.values],
                    text=[f"{v:+.2f}" for v in corr_series.values],
                    textposition="outside",
                    cliponaxis=False,
                )
            )

            style_fig(bar, None, height=max(300, 44 * len(corr_series) + 90))

            bar.update_layout(hovermode="closest", showlegend=False)
            bar.update_xaxes(
                title_text="Relation with demand (-1 to +1)",
                zeroline=True,
                zerolinecolor="#475569",
            )

            st.plotly_chart(bar, **STRETCH)

            st.caption("Green: demand rises with the factor. Red: demand falls.")

            # ---- Chart 2: one factor vs demand ----

            section("See one factor in detail")

            picked = st.selectbox(
                "Weather factor",
                factor_columns,
                format_func=lambda c: WEATHER_FACTORS[c],
                key="impact_factor",
            )

            sub = joined[[picked, target]].dropna()

            bins = pd.qcut(sub[picked], q=12, duplicates="drop")

            average = sub.groupby(bins, observed=True).agg(
                x=(picked, "mean"),
                y=(target, "mean"),
            )

            line = go.Figure()

            line.add_trace(
                go.Scatter(
                    x=sub[picked],
                    y=sub[target],
                    name="Daily values",
                    mode="markers",
                    marker=dict(size=4, color="rgba(56,189,248,.25)"),
                )
            )

            line.add_trace(
                go.Scatter(
                    x=average["x"],
                    y=average["y"],
                    name="Average demand",
                    mode="lines+markers",
                    line=dict(color=AMBER, width=3),
                    marker=dict(size=8, color=AMBER),
                )
            )

            style_fig(line, f"Demand vs {WEATHER_FACTORS[picked]}", height=420)

            line.update_layout(hovermode="closest")
            line.update_xaxes(title_text=WEATHER_FACTORS[picked])
            line.update_yaxes(title_text=f"{measure} ({unit})")

            st.plotly_chart(line, **STRETCH)

            low_demand = float(average["y"].iloc[0])
            high_demand = float(average["y"].iloc[-1])

            st.caption(
                f"From the lowest to the highest {WEATHER_FACTORS[picked].split(' (')[0].lower()}, "
                f"average demand moves from {low_demand:,.0f} to {high_demand:,.0f} {unit} "
                f"({(high_demand / low_demand - 1) * 100:+.1f}%)."
            )

# ============================================================================
# 8. FOOTER
# ============================================================================

st.markdown(
    "<div class='dg-footer'>"
    "<b>NeuralGrid</b> · Electricity demand forecasting for Delhi. "
    "Daily hybrid forecasts use separate peak and energy models. "
    "Short-term curves require recent continuous "
    "5-minute demand history. All predictions are estimates and "
    "should be interpreted with their data and model limitations."
    "</div>",
    unsafe_allow_html=True,
)

#python -m streamlit run app.py