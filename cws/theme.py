"""Display themes for the Streamlit app (no Streamlit import, so every colour here can be unit-tested).

Three display modes, chosen in the sidebar:
  Task-Adaptive (Default)  graphite page, and each tab gets its own scoped palette:
                             Analyse audio     -> Field Station Workbench  (charcoal, steel slate, ochre / rust)
                             Expert queue      -> Field Recording Logbook  (light stone paper, charcoal ink, terracotta)
                             Two-recorder GIS  -> Night Survey Telemetry   (deep graphite, slate, signal orange / steel blue)
  Field Station Dark       one dark graphite palette for every tab
  Field Logbook Light      one light stone-paper palette for every tab

Hard rule: no green and no purple anywhere (tests/test_theme.py audits every hex colour by hue). The Accept tone is a muted teal
(hue ~171 deg), just outside the green band. Streamlit's own
green (success alerts, etc.) is remapped to steel blue via `greenColor`/`violetColor` in .streamlit/config.toml, with
CSS fallbacks here for versions that ignore those keys.

Scoping: each tab drops an invisible marker (`<div class="ws-analyse">`) as its first element and the CSS targets
`[data-testid="stTabPanel"]:has(.ws-analyse)`. `:has()` needs Chrome 105+, Firefox 121+ or Safari 15.4+.
"""
import functools
import html as _html
import json as _json
from datetime import datetime, timedelta, timezone


ADAPTIVE = "Task-Adaptive (Default)"
STATION_DARK = "Field Station Dark"
LOGBOOK_LIGHT = "Field Logbook Light"
MODES = [ADAPTIVE, STATION_DARK, LOGBOOK_LIGHT]

STEEL, SIGNAL = "#4A7C96", "#E65100"           # also used by the map (cws/gis.py) and matplotlib figures (cws/viz.py)
OCHRE, RUST, TERRACOTTA = "#D99B26", "#C85A17", "#B24A15"
AMBER = "#D97706"

# Palettes. Keys: bg page/panel, panel cards, ink text, muted captions, line borders, line2 stronger borders (inputs),
# accent/accent2 highlights, ok/warn/note alert accents, dark = True for dark palettes.
# Enterprise Matte surface tokens (dark modes): deep graphite page, slate cards, elevated inputs, white hairlines at low alpha.
SURFACE_BG, SURFACE_CARD, SURFACE_ELEV, HEADER_TINT = "#0E1116", "#151921", "#1B202A", "#181D26"
HAIRLINE, HAIRLINE2, HAIRLINE_HOVER = "rgba(255, 255, 255, 0.08)", "rgba(255, 255, 255, 0.14)", "rgba(255, 255, 255, 0.24)"
TRANSITION = "all 0.16s ease"                                    # every hover: border brightness shift + translateY(-1px), no glow

WORKBENCH = dict(name="Field Station Workbench", marker="ws-analyse", dark=True,
                 bg=SURFACE_BG, panel=SURFACE_CARD, elev=SURFACE_ELEV, hover=HAIRLINE_HOVER, ink="#F4F5F7", muted="#B4BAC3",
                 line=HAIRLINE, line2=HAIRLINE2,
                 accent=OCHRE, accent2=RUST, ok=STEEL, warn=SIGNAL, note=OCHRE, on_accent="#1A1D20")
# Field Logbook Light tokens: --bg / --card-bg / --card-elevated / --text-primary / --text-muted / --border
LIGHT_BG, LIGHT_CARD, LIGHT_ELEV, LIGHT_INK, LIGHT_MUTED, LIGHT_BORDER = "#F8FAFC", "#FFFFFF", "#F1F5F9", "#0F172A", "#475569", "#CBD5E1"
LIGHT_BORDER_HOVER, LIGHT_BTN_TEXT = "#94A3B8", "#1E293B"
LOGBOOK = dict(name="Field Recording Logbook", marker="ws-queue", dark=False,
               bg=LIGHT_BG, panel=LIGHT_CARD, elev=LIGHT_CARD, hover=LIGHT_BORDER_HOVER, ink=LIGHT_INK, muted=LIGHT_MUTED, line=LIGHT_BORDER, line2=LIGHT_BORDER,
               accent=TERRACOTTA, accent2=TERRACOTTA, ok=STEEL, warn=TERRACOTTA, note="#6B7380", on_accent="#FFFFFF")
QUEUE_DARK = dict(name="Field Recording Logbook (dark)", marker="ws-queue", dark=True,
                  bg=SURFACE_BG, panel=SURFACE_CARD, elev=SURFACE_ELEV, hover=HAIRLINE_HOVER, ink="#F4F5F7", muted="#B4BAC3",
                  line=HAIRLINE, line2=HAIRLINE2,
                  accent="#E8833A", accent2="#E8833A", ok=STEEL, warn=SIGNAL, note="#8C95A3", on_accent="#1A1D20")
TELEMETRY = dict(name="Night Survey Telemetry", marker="ws-gis", dark=True,
                 bg=SURFACE_BG, panel=SURFACE_CARD, elev=SURFACE_ELEV, hover=HAIRLINE_HOVER, ink="#F4F5F7", muted="#B4BAC3",
                 line=HAIRLINE, line2=HAIRLINE2,
                 accent=SIGNAL, accent2=STEEL, ok=STEEL, warn=SIGNAL, note=STEEL, on_accent="#1A1D20")
FIELD_DARK = dict(name="Field Station Dark", marker=None, dark=True,
                  bg=SURFACE_BG, panel=SURFACE_CARD, elev=SURFACE_ELEV, hover=HAIRLINE_HOVER, ink="#F4F5F7", muted="#B4BAC3",
                  line=HAIRLINE, line2=HAIRLINE2,
                  accent=OCHRE, accent2=RUST, ok=STEEL, warn=SIGNAL, note=OCHRE, on_accent="#1A1D20")
TAB_PALETTES = [WORKBENCH, QUEUE_DARK, TELEMETRY]
ALL_PALETTES = TAB_PALETTES + [FIELD_DARK, LOGBOOK]

# IUCN markers (emoji): none green or purple. LC uses blue.
STATUS_ICON = {"CR": "🔴", "EN": "🔴", "VU": "🟠", "NT": "🟡", "LC": "🔵", "DD": "⚪", "NE": "⚪", "TBD": "⚪"}


def tab_marker(palette: dict) -> str:
    """Invisible element placed first in a tab so CSS can scope to that tab's panel."""
    return f'<div class="ws-marker {palette["marker"]}"></div>'


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _rules(scope: str, p: dict, panel: bool) -> str:
    """CSS for one palette. `scope` is a selector that contains the widgets; panel=True also paints the scope itself."""
    s = scope
    ink, muted, line, line2 = p["ink"], p["muted"], p["line"], p["line2"]
    scheme = "dark" if p["dark"] else "light"
    out = []
    if panel:
        out.append(f"{s}{{background:{p['bg']};border:1px solid {line};border-radius:14px;padding:1.2rem 1.4rem 1.4rem 1.4rem;color:{ink};}}")
    # text
    out.append(f"{s} h1,{s} h2,{s} h3,{s} h4,{s} h5{{color:{ink} !important;}}")
    out.append(f"{s} [data-testid='stMarkdownContainer'] p,{s} [data-testid='stMarkdownContainer'] li,"
               f"{s} [data-testid='stWidgetLabel'] p,{s} [data-testid='stWidgetLabel'] label{{color:{ink};}}")
    out.append(f"{s} [data-testid='stCaptionContainer'],{s} [data-testid='stCaptionContainer'] p{{color:{muted} !important;}}")
    # metric cards
    out.append(f"{s} [data-testid='stMetric']{{background:{p['panel']};border:1px solid {line};border-radius:12px;padding:12px 16px;}}")
    value = p["accent"] if p["dark"] else p["ink"]                      # light mode: crisp dark slate numbers, never accent-on-white
    out.append(f"{s} [data-testid='stMetricValue'],{s} [data-testid='stMetricValue'] *{{color:{value} !important;}}")
    out.append(f"{s} [data-testid='stMetricLabel'],{s} [data-testid='stMetricLabel'] *{{white-space:normal !important;overflow:visible !important;text-overflow:unset !important;}}")
    out.append(f"{s} [data-testid='stMetricLabel'],{s} [data-testid='stMetricLabel'] *{{color:{muted} !important;}}")
    # alerts: recoloured by variant (success -> steel blue, warning -> signal/terracotta, info -> note, error -> accent2)
    out.append(f"{s} [data-testid='stAlertContainer']{{background:{rgba(p['note'], 0.12)};border:1px solid {line};"
               f"border-left:4px solid {p['note']};border-radius:10px;}}")
    for variant, colour in (("Success", p["ok"]), ("Warning", p["warn"]), ("Error", p["accent2"])):
        out.append(f"{s} [data-testid='stAlertContainer']:has([data-testid='stAlertContent{variant}']){{"
                   f"background:{rgba(colour, 0.14)};border-left-color:{colour};}}")
    out.append(f"{s} [data-testid^='stAlertContent'],{s} [data-testid^='stAlertContent'] *{{color:{ink} !important;}}")
    # buttons
    out.append(f"{s} [data-testid='stBaseButton-secondary']{{background:{p['elev']};color:{ink};border:1px solid {line2};transition:{TRANSITION};}}")
    out.append(f"{s} [data-testid='stBaseButton-secondary']:hover{{border-color:{p['hover']};color:{ink};"
               + (f"background:{LIGHT_ELEV};" if not p["dark"] else "") + "}")
    out.append(f"{s} [data-testid='stBaseButton-primary']{{background:{p['accent']};color:{p['on_accent']};border:1px solid {p['accent']};}}")
    out.append(f"{s} [data-testid='stBaseButton-primary']:hover{{filter:brightness(1.08);}}")
    out.append(f"{s} [data-testid='stBaseButton-primary'],{s} [data-testid='stBaseButton-primary'] *{{color:{p['on_accent']} !important;}}")
    out.append(f"{s} [data-testid='stBaseButton-secondary']:hover p{{color:{ink};}}")
    # inputs. Streamlit 1.5x+ no longer exposes data-baseweb, so target stable test-ids and `div:has(> input)`
    controls = (f"{s} [data-testid='stTextInputRootElement'],{s} [data-testid='stNumberInputContainer'],"
                f"{s} [data-testid='stDateInputField'],{s} [data-testid='stTextAreaRootElement'],"
                f"{s} [data-testid='stSelectbox'] div:has(> input),{s} [data-testid='stMultiSelect'] div:has(> input)")
    out.append(f"{controls}{{background:{p['elev']} !important;border-color:{line2} !important;}}")
    out.append(f"{s} input,{s} textarea{{color:{ink} !important;-webkit-text-fill-color:{ink};}}")
    out.append(f"{s} [data-testid='stSelectbox'] div:has(> input),{s} [data-testid='stSelectbox'] div:has(> input) *{{color:{ink};}}")
    out.append(f"{s} [data-testid='stNumberInputContainer'] button{{color:{ink};}}")
    # expanders, bordered containers, audio, dataframes
    out.append(f"{s} [data-testid='stExpander'] details{{background:{p['elev']};border:1px solid {line};border-radius:10px;}}")
    out.append(f"{s} [data-testid='stExpander'] summary{{background:transparent !important;}}")
    out.append(f"{s} [data-testid='stExpander'] summary,{s} [data-testid='stExpander'] summary *{{color:{ink} !important;}}")
    out.append(f"{s} [data-testid='stTooltipIcon'],{s} [data-testid='stTooltipIcon'] svg{{color:{muted} !important;stroke:{muted} !important;opacity:1 !important;}}")
    # review cards (containers created with key="card_...", which Streamlit exposes as a class)
    out.append(f"{s} [class*='st-key-card_']{{background:{p['panel']};border:1px solid {line2} !important;border-radius:12px;}}")
    out.append(f"{s} audio{{color-scheme:{scheme};}}")
    if not p["dark"]:
        out.append(f"{s} [data-testid='stDataFrame']{{filter:invert(0.93) hue-rotate(180deg);border-radius:8px;}}")
        out.append(f"{s} [data-testid='stCheckbox'] label:has(input:not(:checked)) > div:not([data-testid])"
                   f"{{background:{p['panel']} !important;border-color:{line2} !important;}}")
        out.append(f"{s} [data-testid='stRadioOption']:has(input:not(:checked)) > div > div:first-child"
                   f"{{background:{p['panel']} !important;border-color:{line2} !important;}}")
        out.append(f"{s} button[role='tab']{{color:{muted};}}{s} button[role='tab'][aria-selected='true']{{color:{p['accent']};}}")
    # checked radios and checkboxes follow the palette's accent instead of the theme's ochre
    out.append(f"{s} [data-testid='stRadioOption']:has(input:checked) > div > div:first-child"
               f"{{background:{p['accent']} !important;border-color:{p['accent']} !important;}}")
    out.append(f"{s} [data-testid='stCheckbox'] label:has(input:checked) > div:not([data-testid])"
               f"{{background:{p['accent']} !important;border-color:{p['accent']} !important;}}")
    out.append(f"{s} [data-testid='stCheckbox'] label:has(input:disabled){{opacity:0.6;cursor:not-allowed;}}")
    # progress bars: track and fill (the fill is the only direct child div of the track)
    out.append(f"{s} [data-testid='stProgressBarTrack']{{background:{line2 if not p['dark'] else line};}}")
    out.append(f"{s} [data-testid='stProgressBarTrack'] > div{{background:{p['accent']};}}")
    return "\n".join(out)


def _metric_hover(scope: str, p: dict) -> str:
    """Same lift + border highlight as the top KPI cards, for st.metric cards inside tab panels."""
    m = f"{scope} [data-testid='stMetric']"
    return (f"{m}{{transition:{TRANSITION};cursor:default;}}"
            f"{m}:hover{{transform:translateY(-1px);border-color:{p['hover']};}}")


def _range_css(p: dict) -> str:
    """Geographic range guardrail cards: alternate steel blue / amber-orange, whatever the verdict."""
    out = [f".cws-range{{border:1px solid {p['line']};border-left:4px solid var(--c);background:var(--t);border-radius:10px;"
           f"padding:10px 14px;margin:0 0 10px 0;color:{p['ink']};line-height:1.45;}}"
           f".cws-range-tag{{display:inline-block;margin-left:8px;padding:1px 8px;border-radius:999px;font-size:.7rem;font-weight:700;"
           f"letter-spacing:.3px;text-transform:uppercase;background:var(--c);color:#FFFFFF;vertical-align:middle;}}"]
    for k, colour in (("a", STEEL), ("b", AMBER)):
        out.append(f".cws-range-{k}{{--c:{colour};--t:{rgba(colour, 0.14)};}}")
    return "".join(out)


def _banner(p: dict) -> str:
    if p["dark"]:
        bg, border, title, sub = f"linear-gradient(120deg,{SURFACE_ELEV} 0%,{SURFACE_CARD} 60%,{SURFACE_BG} 100%)", HAIRLINE2, "#F4F5F7", "#B4BAC3"
    else:
        bg, border, title, sub = f"linear-gradient(120deg,{LIGHT_CARD} 0%,{LIGHT_BG} 60%,{LIGHT_ELEV} 100%)", LIGHT_BORDER, LIGHT_INK, LIGHT_MUTED
    return (f".cws-banner{{background:{bg};border:1px solid {border};border-left:6px solid {p['accent']};border-radius:14px;"
            f"padding:18px 26px;margin:0 0 14px 0}}"
            f".cws-title{{color:{title};font-size:1.65rem;font-weight:700;letter-spacing:.2px;line-height:1.25}}"
            f".cws-sub{{color:{sub};font-size:.92rem;margin-top:4px}}")


def _kpi_css(p: dict) -> str:
    """Custom KPI cards: labels wrap (never an ellipsis); gentle lift on hover."""
    return (f".cws-kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin:0 0 10px 0;}}"
            f"@media (max-width:900px){{.cws-kpis{{grid-template-columns:repeat(2,minmax(0,1fr));}}}}"
            f".cws-kpi{{background:{p['panel']};border:1px solid {p['line']};border-radius:12px;padding:12px 16px;"
            f"cursor:default;transition:{TRANSITION};}}"
            f".cws-kpi:hover{{transform:translateY(-1px);border-color:{p['hover']};}}"
            f".cws-kpi-label{{color:{p['muted']};font-size:.875rem;line-height:1.3;white-space:normal;overflow:visible;"
            f"text-overflow:unset;overflow-wrap:anywhere;}}"
            f".cws-kpi-value{{color:{p['accent'] if p['dark'] else p['ink']};font-size:2.1rem;font-weight:600;line-height:1.25;margin-top:2px;}}"
            f".cws-kpi-sub{{color:{p['muted']};font-size:.8rem;line-height:1.3;margin-top:4px;white-space:normal;}}")


def _badge_css(p: dict) -> str:
    return (f".cws-badge{{background:{p['panel']};border:1px solid {p['line']};border-left:4px solid {p['accent']};"
            f"border-radius:10px;padding:10px 12px;margin:0 0 8px 0;font-size:.8rem;}}"
            f".cws-badge-title{{color:{p['accent']};font-weight:700;letter-spacing:.4px;text-transform:uppercase;font-size:.7rem;margin-bottom:4px;}}"
            f".cws-badge-row{{display:flex;justify-content:space-between;gap:8px;color:{p['muted']};line-height:1.6;}}"
            f".cws-badge-row b{{color:{p['ink']};font-weight:600;text-align:right;overflow-wrap:anywhere;}}")


# Expert-queue action buttons (same in every mode): three hollow dark-surface pills stacked on the right of each card, in muted
# enterprise tones. (border, text, hover fill, hover border)
BTN_SURFACE = "#13171F"
ACCEPT_TONES = ("#2E6F65", "#4BA396", "#182624", "#3D8B7E")      # muted sage / teal
VALIDATE_TONES = ("#3B6E8C", "#6BA3C4", "#17222B", "#4E89AC")    # muted slate steel blue
REJECT_TONES = ("#943C3C", "#D16B6B", "#261717", "#B34B4B")      # muted terracotta / rust
UNDO_TONES = ("rgba(255, 255, 255, 0.16)", "#94A3B8", "#1E2430", "rgba(255, 255, 255, 0.28)", "#E2E8F0")   # border, text, hover fill, hover border, hover text
ACCEPT, VALIDATE, REJECT = ACCEPT_TONES[0], VALIDATE_TONES[0], REJECT_TONES[0]
AMBER_OCHRE, AMBER_OCHRE_HOVER, AMBER_TEXT = "#B4691E", "#C97826", "#D98A36"
STRONG = "[data-testid='stApp'][data-testid='stApp'][data-testid='stApp']"     # repeated attribute selectors out-rank the per-tab palette rules


# Light-mode versions (Field Logbook Light): white pills, 1px matte borders, matte-accent text, tinted hover fill + darker border
LIGHT_ACCEPT_TONES = ("#2E6F65", "#2E6F65", "#EAF3F1", "#245A52")
LIGHT_VALIDATE_TONES = ("#3B6E8C", "#3B6E8C", "#E9F0F5", "#2D566F")
LIGHT_REJECT_TONES = ("#943C3C", "#943C3C", "#F8ECEC", "#772F2F")
LIGHT_UNDO_TONES = (LIGHT_BORDER, LIGHT_BTN_TEXT, LIGHT_ELEV, LIGHT_BORDER_HOVER, LIGHT_INK)


def _action_css(light: bool = False) -> str:
    surface, width = (LIGHT_CARD, "1px") if light else (BTN_SURFACE, "1.5px")
    accept_t, validate_t, reject_t, undo_t = ((LIGHT_ACCEPT_TONES, LIGHT_VALIDATE_TONES, LIGHT_REJECT_TONES, LIGHT_UNDO_TONES) if light
                                              else (ACCEPT_TONES, VALIDATE_TONES, REJECT_TONES, UNDO_TONES))
    b = STRONG + " [class*='st-key-{k}_'][class*='st-key-{k}_'] button"
    def rule(key, tones):
        border, text, hover_fill, hover_border = tones
        s = b.format(k=key)
        return (f"{s}{{background:{surface} !important;border:{width} solid {border} !important;border-radius:999px !important;width:100%;"
                f"font-weight:600;transition:{TRANSITION};box-shadow:none !important;}}"
                f"{s}, {s} *{{color:{text} !important;}}"
                f"{s}:hover:not(:disabled){{transform:translateY(-1px);background:{hover_fill} !important;border-color:{hover_border} !important;}}"
                f"{s}:disabled{{opacity:0.45;cursor:not-allowed;transform:none;}}")
    ub, ut, uhf, uhb, uht = undo_t
    u = STRONG + " [class*='st-key-undo_'][class*='st-key-undo_'] button"
    undo = (f"{u}{{background:{surface} !important;border:1px solid {ub} !important;transition:{TRANSITION};box-shadow:none !important;}}"
            f"{u}, {u} *{{color:{ut} !important;}}"
            f"{u}:hover:not(:disabled){{transform:translateY(-1px);background:{uhf} !important;border-color:{uhb} !important;}}"
            f"{u}:hover:not(:disabled), {u}:hover:not(:disabled) *{{color:{uht} !important;}}")
    # primary actions: matte amber-ochre, white text, no glow (the keyed Accept pill above out-ranks this rule)
    keys = ("gate_demo", "stepup_verify", "stepup_demo")
    sel = [STRONG + " [data-testid='stBaseButton-primary']"] + [f"{STRONG} [class*='st-key-{k}'] button" for k in keys]
    prim = (",".join(sel) + f"{{background:{AMBER_OCHRE} !important;border:1px solid {AMBER_OCHRE} !important;box-shadow:none !important;"
            f"transition:{TRANSITION};}}"
            + ",".join(x + ", " + x + " *" for x in sel) + "{color:#FFFFFF !important;}"
            + ",".join(x + ":hover:not(:disabled)" for x in sel) + f"{{background:{AMBER_OCHRE_HOVER} !important;border-color:{AMBER_OCHRE_HOVER} !important;"
            f"transform:translateY(-1px);filter:none !important;}}")
    return "\n".join((rule("accept", accept_t), rule("validate", validate_t), rule("reject", reject_t), undo, prim))


def _mix_white(hex_color: str, amount: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * amount) for c in (r, g, b))


# Verified & Reviewed: each table sits in a matte card with a hairline border in its status colour, a tinted header band carrying
# a status pill (drawn by CSS from the heading), and a border brightness shift on hover.
TABLE_CARDS = {  # kind: (border, pill fill, pill text, pill label)
    "accepted": (ACCEPT_TONES[0], "rgba(46, 111, 101, 0.18)", ACCEPT_TONES[1], "Accepted"),
    "validated": (VALIDATE_TONES[0], "rgba(59, 110, 140, 0.18)", VALIDATE_TONES[1], "Validated"),
    "rejected": (REJECT_TONES[0], "rgba(148, 60, 60, 0.18)", REJECT_TONES[1], "Rejected"),
    "spotchecked": ("#B4691E", "rgba(180, 105, 30, 0.18)", "#D98A36", "Spot-checked"),
}


# light-mode pill fills/texts for the same four cards: tinted fill, darker matte text (WCAG-friendly on white)
LIGHT_TABLE_PILLS = {"accepted": ("rgba(46, 111, 101, 0.12)", "#1F5A50"), "validated": ("rgba(59, 110, 140, 0.12)", "#2D5873"),
                     "rejected": ("rgba(148, 60, 60, 0.10)", "#7A2F2F"), "spotchecked": ("rgba(180, 105, 30, 0.14)", "#8A4F14")}


def _mix_black(hex_color: str, amount: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02X%02X%02X" % tuple(round(c * (1 - amount)) for c in (r, g, b))


def _table_css(light: bool = False) -> str:
    out = []
    for kind, (c, fill, text, label) in TABLE_CARDS.items():
        s = f"[data-testid='stApp'] [class*='st-key-vrtable_{kind}']"
        if light:                      # white card, #F1F5F9 header band carrying a high-contrast matte pill, darker border on hover
            lfill, ltext = LIGHT_TABLE_PILLS[kind]
            out.append(f"{s}{{background:{LIGHT_CARD};border:1px solid {c};border-radius:12px;padding:14px 18px;margin:0 0 18px 0;"
                       f"transition:{TRANSITION};}}"
                       f"{s}:hover{{transform:translateY(-1px);border-color:{_mix_black(c, 0.25)};}}"
                       f"{s} [data-testid='stHeading']{{background:{LIGHT_ELEV};margin:-14px -18px 12px -18px;padding:10px 18px;"
                       f"border-bottom:1px solid {LIGHT_BORDER};border-radius:11px 11px 0 0;}}"
                       f"{s} [data-testid='stHeading'] h3{{padding:0;margin:0;color:{LIGHT_INK} !important;}}"
                       f"{s} [data-testid='stHeading'] h3::after{{content:'{label}';display:inline-block;margin-left:12px;padding:2px 10px;"
                       f"border-radius:999px;font-size:0.68rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;"
                       f"vertical-align:middle;border:1px solid {c};background:{lfill};color:{ltext};}}")
            continue
        out.append(f"{s}{{background:{SURFACE_CARD};border:1px solid {c};border-radius:12px;padding:14px 18px;margin:0 0 18px 0;"
                   f"transition:{TRANSITION};}}"
                   f"{s}:hover{{transform:translateY(-1px);border-color:{_mix_white(c, 0.28)};}}"
                   f"{s} [data-testid='stHeading']{{background:{HEADER_TINT};margin:-14px -18px 12px -18px;padding:10px 18px;"
                   f"border-bottom:1px solid {HAIRLINE};border-radius:11px 11px 0 0;}}"
                   f"{s} [data-testid='stHeading'] h3{{padding:0;margin:0;}}"
                   f"{s} [data-testid='stHeading'] h3::after{{content:'{label}';display:inline-block;margin-left:12px;padding:2px 10px;"
                   f"border-radius:999px;font-size:0.68rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;"
                   f"vertical-align:middle;background:{fill};color:{text};}}")
    return "\n".join(out)


# ---- Security & Audit category filter: matte slate pills, hairline border, restrained amber-ochre selection, no fills/gradients/glows
def _audit_filter_css(light: bool = False) -> str:
    w = "[data-testid='stApp'] [class*='st-key-audit_filter']"
    pill = f"{w} label[data-testid='stRadioOption']"
    if light:                          # white pills, #CBD5E1 border, slate text; hover = #F1F5F9 + darker border; selected = amber-ochre outline
        return (f"{pill}{{background:{LIGHT_CARD};border:1px solid {LIGHT_BORDER};border-radius:999px;padding:5px 16px;margin:0 8px 6px 0;"
                f"transition:{TRANSITION};box-shadow:none;cursor:pointer;}}"
                f"{pill}, {pill} p{{color:{LIGHT_BTN_TEXT} !important;}}"
                f"{pill} > div > div:first-child{{display:none;}}"
                f"{pill}:hover{{transform:translateY(-1px);background:{LIGHT_ELEV};border-color:{LIGHT_BORDER_HOVER};}}"
                f"{pill}[data-selected='true']{{border:1px solid {AMBER_OCHRE};background:#FBF3E9;}}"
                f"{pill}[data-selected='true'], {pill}[data-selected='true'] p{{color:#8A4F14 !important;}}")
    return (f"{pill}{{background:{SURFACE_CARD};border:1px solid {HAIRLINE};border-radius:999px;padding:5px 16px;margin:0 8px 6px 0;"
            f"transition:{TRANSITION};box-shadow:none;cursor:pointer;}}"
            f"{pill} > div > div:first-child{{display:none;}}"                              # the round radio dot: the pill border is the indicator
            f"{pill}:hover{{transform:translateY(-1px);border-color:{HAIRLINE_HOVER};}}"
            f"{pill}[data-selected='true']{{border:1px solid {AMBER_OCHRE};}}"
            f"{pill}[data-selected='true'], {pill}[data-selected='true'] p{{color:{AMBER_TEXT} !important;}}")


# ---- Security & Audit table: a custom matte HTML table filled from the real hash-chain entries -------------------------------------
_TONES = {   # tone: (border, text, fill)
    "rust": ("#943C3C", "#D16B6B", "rgba(148, 60, 60, 0.16)"),
    "amber": ("#B4691E", "#D98A36", "rgba(180, 105, 30, 0.16)"),
    "teal": ("#2E6F65", "#4BA396", "rgba(46, 111, 101, 0.16)"),
    "blue": ("#3B6E8C", "#6BA3C4", "rgba(59, 110, 140, 0.16)"),
    "slate": ("rgba(255, 255, 255, 0.16)", "#94A3B8", "rgba(255, 255, 255, 0.04)"),
}
_EVENT_CATEGORY = {   # lower-case event -> (tone, pill label); names from the brief are kept as aliases of the ones this app really writes
    **{e: ("rust", "Blocked · Intrusion") for e in ("blocked_login", "login_domain_blocked", "waf_block", "waf_input_blocked")},
    **{e: ("rust", "Critical · Lockout") for e in ("lockout", "auth_lockout_triggered", "settings_lockout_triggered", "settings_step_up_lockout")},
    **{e: ("rust", "Blocked · Denied") for e in ("permission_denied", "gps_unmask_denied", "settings_demo_unlock_denied")},
    "unreadable_line": ("rust", "Critical · Unreadable"),
    **{e: ("amber", "Warning · Auth Fail") for e in ("login_failed", "passkey_failed", "auth_otp_failed", "settings_otp_failed",
                                                      "settings_step_up_failed", "settings_step_up_expired", "settings_step_up_no_phone")},
    **{e: ("blue", "Authenticated") for e in ("login", "login_success", "demo_login", "logout", "passkey_enrolled")},
    **{e: ("amber", "Step-Up Privilege") for e in ("gps_unmask", "gps_remask", "settings_demo_unlock", "settings_otp_unmask", "settings_relocked",
                                                    "settings_step_up_otp_sent", "settings_step_up_unlocked", "settings_step_up_relocked")},
    "queue_accept": ("teal", "Triage · Accepted"),
    "queue_spot_check": ("teal", "Triage · Spot-Checked"),
    "queue_validate": ("blue", "Triage · Validated"),
    "queue_reject": ("rust", "Triage · Rejected"),
    "queue_undo": ("slate", "Triage · Undone"),
    "queue_spot_uncheck": ("slate", "Triage · Spot-Check Undone"),
    "auto_watchdog_start": ("blue", "Autonomous · Watchdog Start"),
    "auto_publish": ("teal", "Autonomous · Published"),
    "auto_quarantine": ("amber", "Autonomous · Quarantined"),
    "auto_watchdog_done": ("blue", "Autonomous · Run Complete"),
    "vault_store": ("slate", "Vault · Archived"),
    "vault_open": ("amber", "Vault · Opened"),
    "vault_download": ("amber", "Vault · Downloaded"),
    "vault_denied": ("rust", "Blocked · Vault"),
    "vault_integrity_failed": ("rust", "Critical · Checksum"),
}
AUDIT_COLUMNS = ("#", "Timestamp (IST)", "Actor / Identity", "Event Type", "Category Badge", "Event Details & Cryptographic Context", "Entry Hash (SHA-256)")
_IST = timezone(timedelta(hours=5, minutes=30))


def audit_category(event: str) -> tuple:
    """(tone, label) of the matte pill for an audit event; anything unlisted gets a neutral slate 'System Event' pill."""
    return _EVENT_CATEGORY.get(str(event).lower(), ("slate", "System Event"))


def _ist(ts: str) -> str:
    try:
        d = datetime.strptime(str(ts), "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
    except ValueError:
        try:
            d = datetime.strptime(str(ts), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            return str(ts)
    return d.astimezone(_IST).strftime("%Y-%m-%d %H:%M:%S")


def audit_table_html(entries, limit: int = 200) -> str:
    """The audit table as one HTML string, newest entry first. Every cell comes from the real chain entries and is HTML-escaped
    (actor names and details can contain attacker-supplied text)."""
    esc = lambda v: _html.escape(str(v), quote=True)
    rows = []
    for e in list(entries)[::-1][:limit]:
        tone, label = audit_category(e.get("event", ""))
        border, text, fill = _TONES[tone]
        detail = _json.dumps(e.get("detail", {}), sort_keys=True, default=str)
        shown = detail if len(detail) <= 220 else detail[:219] + "…"
        h, ph = str(e.get("entry_hash", "")), str(e.get("prev_hash", ""))
        actor = esc(e.get("actor") or "—") + (f"<span class='cws-au-sub'>{esc(e['role'])}</span>" if e.get("role") else "")
        rows.append(
            "<tr>"
            f"<td class='cws-au-n'>{esc(e.get('seq', ''))}</td>"
            f"<td class='cws-au-ts'>{esc(_ist(e.get('ts', '')))}</td>"
            f"<td>{actor}</td>"
            f"<td class='cws-au-mono'>{esc(e.get('event', ''))}</td>"
            f"<td><span class='cws-au-pill cws-au-t-{tone}' style='border-color:{border};color:{text};background:{fill};'>{esc(label)}</span></td>"
            f"<td class='cws-au-detail' title='{esc(detail)}'>{esc(shown)}"
            f"<span class='cws-au-sub cws-au-mono' title='{esc(ph)}'>prev {esc(ph[:12] or '—')}{'…' if ph else ''}</span></td>"
            f"<td class='cws-au-mono' title='{esc(h)}'>{esc(h[:16])}{'…' if len(h) > 16 else ''}</td>"
            "</tr>")
    head = "".join(f"<th>{esc(c)}</th>" for c in AUDIT_COLUMNS)
    return f"<div class='cws-au-wrap'><table class='cws-au'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


# Light-mode pill tones for the audit table (the inline dark colours are overridden per tone class): (border, text, fill)
_LIGHT_AU_TONES = {"rust": ("#943C3C", "#7A2F2F", "rgba(148, 60, 60, 0.10)"), "amber": ("#B4691E", "#8A4F14", "rgba(180, 105, 30, 0.12)"),
                   "teal": ("#2E6F65", "#1F5A50", "rgba(46, 111, 101, 0.10)"), "blue": ("#3B6E8C", "#2D5873", "rgba(59, 110, 140, 0.10)"),
                   "slate": (LIGHT_BORDER_HOVER, "#334155", LIGHT_ELEV)}


def _audit_table_css(light: bool = False) -> str:
    if light:
        pills = "".join(f".cws-au-pill.cws-au-t-{t}{{border-color:{b} !important;color:{c} !important;background:{f} !important;}}"
                        for t, (b, c, f) in _LIGHT_AU_TONES.items())
        return (f".cws-au-wrap{{overflow-x:auto;border:1px solid {LIGHT_BORDER};border-radius:12px;background:{LIGHT_CARD};margin:4px 0 14px 0;}}"
                f".cws-au{{width:100%;min-width:1180px;border-collapse:collapse;font-size:0.82rem;color:{LIGHT_INK};}}"
                f".cws-au th{{background:{LIGHT_ELEV};color:{LIGHT_MUTED};text-align:left;font-weight:600;font-size:0.7rem;letter-spacing:0.06em;"
                f"text-transform:uppercase;padding:10px 14px;border-bottom:1px solid {LIGHT_BORDER};white-space:nowrap;}}"
                f".cws-au td{{background:{LIGHT_CARD};color:{LIGHT_INK};padding:9px 14px;border-bottom:1px solid {LIGHT_BORDER};vertical-align:top;"
                f"transition:{TRANSITION};}}"
                f".cws-au tbody tr:last-child td{{border-bottom:none;}}"
                f".cws-au tbody tr:hover td{{background:{LIGHT_BG};}}"
                f".cws-au-n{{color:{LIGHT_MUTED} !important;text-align:right;}} .cws-au-ts{{white-space:nowrap;}}"
                f".cws-au-mono{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:0.76rem;}}"
                f".cws-au-detail{{max-width:420px;word-break:break-word;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
                f"font-size:0.74rem;color:#334155 !important;}}"
                f".cws-au-sub{{display:block;color:{LIGHT_MUTED};font-size:0.7rem;margin-top:2px;}}"
                f".cws-au-pill{{display:inline-block;padding:2px 10px;border:1px solid;border-radius:999px;font-size:0.7rem;font-weight:600;"
                f"white-space:nowrap;box-shadow:none;}}" + pills)
    return (f".cws-au-wrap{{overflow-x:auto;border:1px solid {HAIRLINE};border-radius:12px;background:{SURFACE_CARD};margin:4px 0 14px 0;}}"
            f".cws-au{{width:100%;min-width:1180px;border-collapse:collapse;font-size:0.82rem;color:#E2E8F0;}}"
            f".cws-au th{{background:{SURFACE_ELEV};color:#94A3B8;text-align:left;font-weight:600;font-size:0.7rem;letter-spacing:0.06em;"
            f"text-transform:uppercase;padding:10px 14px;border-bottom:1px solid {HAIRLINE};white-space:nowrap;}}"
            f".cws-au td{{background:{SURFACE_CARD};padding:9px 14px;border-bottom:1px solid {HAIRLINE};vertical-align:top;transition:{TRANSITION};}}"
            f".cws-au tbody tr:last-child td{{border-bottom:none;}}"
            f".cws-au tbody tr:hover td{{background:{HEADER_TINT};}}"
            f".cws-au-n{{color:#94A3B8;text-align:right;}} .cws-au-ts{{white-space:nowrap;}}"
            f".cws-au-mono{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:0.76rem;}}"
            f".cws-au-detail{{max-width:420px;word-break:break-word;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:0.74rem;color:#B4BAC3;}}"
            f".cws-au-sub{{display:block;color:#7C8696;font-size:0.7rem;margin-top:2px;}}"
            f".cws-au-pill{{display:inline-block;padding:2px 10px;border:1px solid;border-radius:999px;font-size:0.7rem;font-weight:600;"
            f"white-space:nowrap;box-shadow:none;}}")


# ---- Autonomous Summary Strip: three matte badges (value is computed by cws.autonomous.badges, never typed in)
def auto_strip_html(badges) -> str:
    """badges: [(label, value, note, ok)]. ok -> teal rule, otherwise amber rule (a number that is not a clean pass is never styled as one)."""
    esc = lambda v: _html.escape(str(v), quote=True)
    cells = "".join(f"<div class='cws-ab cws-ab-{'ok' if ok else 'warn'}'><div class='cws-ab-l'>{esc(label)}</div>"
                    f"<div class='cws-ab-v'>{esc(value)}</div><div class='cws-ab-n'>{esc(note)}</div></div>" for label, value, note, ok in badges)
    return f"<div class='cws-ab-strip'>{cells}</div>"


DOMAIN_TONE = {"Bird (Avian)": "blue", "Bat (Ultrasonic)": "amber", "Dual Avian + Ultrasonic": "teal"}


def domain_badge_html(domain: str) -> str:
    tone = DOMAIN_TONE.get(domain, "slate")
    return f"<span class='cws-au-pill cws-au-t-{tone}'>Auto-Detected Domain: {_html.escape(str(domain), quote=True)}</span>"


def domain_table_html(rows) -> str:
    """rows: dicts from WatchdogReport.recordings. One matte row per processed file with its domain badge (all cells escaped)."""
    esc = lambda v: _html.escape(str(v), quote=True)
    head = "".join(f"<th>{h}</th>" for h in ("Recording", "Species / reason", "Domain badge", "Published", "Quarantined", "Engines", "Station", "Router evidence"))
    body = "".join(f"<tr><td class='cws-au-mono'>{esc(r['name'])}</td><td style='min-width:240px'>{esc(r.get('outcome', ''))}</td>"
                   f"<td>{domain_badge_html(r['domain'])}</td><td class='cws-au-n'>{r.get('n_published', 0)}</td>"
                   f"<td class='cws-au-n'>{r.get('n_quarantined', 0)}</td><td>{esc(r['mode'])}</td><td>{esc(r['station'])}</td>"
                   f"<td class='cws-au-detail'>{esc(r['why'])}</td></tr>" for r in rows)
    return f"<div class='cws-au-wrap'><table class='cws-au' style='min-width:1150px'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _auto_css(light: bool = False) -> str:
    card, elev, ink, muted, line = ((LIGHT_CARD, LIGHT_ELEV, LIGHT_INK, "#475569", LIGHT_BORDER) if light
                                    else (SURFACE_CARD, SURFACE_ELEV, "#E2E8F0", "#94A3B8", HAIRLINE))
    ok, warn = ("#2E6F65", "#B4691E")
    hover = LIGHT_BORDER_HOVER if light else HAIRLINE_HOVER
    return (f"[data-testid='stApp'][data-testid='stApp'] .st-key-auto_progress [data-testid='stProgressBarTrack'] > div{{background:{ok} !important;}}"
            f".cws-ab-strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:6px 0 14px 0;}}"
            f".cws-ab{{background:{card};border:1px solid {line};border-left:3px solid {ok};border-radius:12px;padding:12px 16px;"
            f"transition:{TRANSITION};box-shadow:none;}}"
            f".cws-ab-warn{{border-left-color:{warn};}}"
            f".cws-ab:hover{{border-color:{hover};transform:translateY(-1px);}}"
            f".cws-ab-l{{color:{muted};font-size:0.7rem;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;}}"
            f".cws-ab-v{{color:{ink};font-size:1.15rem;font-weight:700;margin:4px 0;line-height:1.25;}}"
            f".cws-ab-n{{color:{muted};font-size:0.74rem;line-height:1.35;}}"
            f".cws-ab-pill{{display:inline-block;padding:2px 10px;border:1px solid {ok};border-radius:999px;font-size:0.7rem;font-weight:600;"
            f"color:{'#1F5A50' if light else '#4BA396'};background:{elev};}}")


# ---- file uploader dropzone: Field Logbook Light only (dark keeps Streamlit's own dark surface, untouched)
def _uploader_css(light: bool = False) -> str:
    if not light:
        return ""
    w = "[data-testid='stApp'][data-testid='stApp'] [data-testid='stFileUploaderDropzone']"
    return (f"{w}{{background:#F8FAFC !important;border:1.5px dashed #2E6F65 !important;border-radius:12px;color:#334155 !important;box-shadow:none !important;}}"
            f"{w} *{{color:#334155 !important;}}"
            f"{w} svg{{color:#2E6F65 !important;fill:#2E6F65 !important;}}"
            f"{w} [data-testid='stFileUploaderDropzoneInstructions'] span:first-child{{color:#0F172A !important;}}"
            f"{w} button{{background:#FFFFFF !important;color:#1E293B !important;border:1px solid #2E6F65 !important;box-shadow:none !important;"
            f"transition:{TRANSITION};}}"
            f"{w} button *{{color:#1E293B !important;}}"
            f"{w} button:hover{{background:#E6F2EF !important;border-color:#2E6F65 !important;color:#1E293B !important;}}")


# ---- OTP boxes (gate login code, Settings step-up code): masked, amber-ochre accent on graphite, in every mode
OTP_BG, OTP_BORDER, OTP_DOT, OTP_FOCUS = "#12151C", "#B4691E", "#D98A36", "#C97826"
OTP_KEYS = ("gate_code", "stepup_code")


def _otp_css(light: bool = False) -> str:
    out = []
    bg, dot, focus = (LIGHT_CARD, LIGHT_INK, "#8A4F14") if light else (OTP_BG, OTP_DOT, OTP_FOCUS)
    ph = LIGHT_MUTED if light else rgba(OTP_DOT, 0.55)
    for k in OTP_KEYS:
        # repeated attribute selectors out-rank the per-tab palette's input rules
        w = f"[data-testid='stApp'][data-testid='stApp'][data-testid='stApp'] [class*='st-key-{k}'][class*='st-key-{k}']"
        out.append(f"{w} [data-testid='stTextInputRootElement']{{background:{bg} !important;border:1.5px solid {OTP_BORDER} !important;"
                   f"border-radius:8px;transition:{TRANSITION};box-shadow:none !important;}}"
                   f"{w} [data-testid='stTextInputRootElement']:focus-within{{box-shadow:none !important;border-color:{focus} !important;}}"
                   f"{w} input{{background:{bg} !important;color:{dot} !important;-webkit-text-fill-color:{dot} !important;"
                   f"letter-spacing:0.25em;font-weight:700;caret-color:{dot};}}"
                   f"{w} input::placeholder{{color:{ph} !important;-webkit-text-fill-color:{ph} !important;"
                   f"letter-spacing:normal;font-weight:400;}}"
                   # no eye icon: the digits must stay masked (shoulder surfing during demos)
                   f"{w} [data-testid='stTextInputRootElement'] button{{display:none !important;}}")
    return "".join(out)


# ---- reruns: keep the page sharp (Streamlit fades stale elements to ~33% while a script runs) + skeleton shimmer placeholders
def _no_dim_css() -> str:
    return ("[data-stale='true'],[data-stale='true'] *,[data-testid='stale-element']{opacity:1 !important;filter:none !important;"
            "transition:none !important;}"
            "[data-testid='stApp'] [data-stale]{opacity:1 !important;filter:none !important;}")


def _skeleton_css(p: dict) -> str:
    base, hi = (SURFACE_CARD, SURFACE_ELEV) if p["dark"] else ("#E2E8F0", LIGHT_ELEV)
    return ("@keyframes cws-shimmer{0%{background-position:-200% 0}100%{background-position:200% 0}}"
            f".cws-sk{{background:{base};background-image:linear-gradient(90deg,{base} 0%,{hi} 50%,{base} 100%);background-size:200% 100%;"
            f"animation:cws-shimmer 1.4s linear infinite;border-radius:12px;}}"
            f".cws-sk-wrap{{margin:6px 0 12px 0;}}"
            f".cws-sk-grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin:0 0 16px 0;}}"
            f"@media (max-width:900px){{.cws-sk-grid{{grid-template-columns:repeat(2,minmax(0,1fr));}}}}"
            f".cws-sk-kpi{{height:92px;border:1px solid {p['line']};}}"
            f".cws-sk-spec{{height:260px;border:1px solid {p['line']};margin:0 0 16px 0;}}"
            f".cws-sk-card{{height:104px;border:1px solid {p['line']};margin:0 0 12px 0;}}"
            f".cws-sk-label{{color:{p['muted']};font-size:.85rem;margin:0 0 10px 2px;}}"
            "@media (prefers-reduced-motion:reduce){.cws-sk{animation:none;}}")


def skeleton_html(label: str = "Working…", kpis: int = 4, cards: int = 3) -> str:
    """Placeholder layout shown while the pipeline runs: 4 sub-KPI boxes, a spectrogram card, then detection cards."""
    esc = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    kpi = '<div class="cws-sk cws-sk-kpi"></div>' * kpis
    card = '<div class="cws-sk cws-sk-card"></div>' * cards
    return (f'<div class="cws-sk-wrap" role="status" aria-live="polite" aria-label="{esc}"><div class="cws-sk-label">{esc}</div>'
            f'<div class="cws-sk-grid">{kpi}</div><div class="cws-sk cws-sk-spec"></div>{card}</div>')


@functools.lru_cache(maxsize=8)
def build_css(mode: str = ADAPTIVE) -> str:
    """<style> block for the chosen display mode."""
    if mode not in MODES:
        mode = ADAPTIVE
    light = mode == LOGBOOK_LIGHT
    base = LOGBOOK if light else FIELD_DARK
    parts = [
        # invisible tab markers must not add a flex gap
        "[data-testid='stElementContainer']:has(.ws-marker){display:none;}",
        _banner(base),
        _kpi_css(base),
        _badge_css(base),
        _action_css(light),
        _table_css(light),
        _otp_css(light), _audit_filter_css(light), _audit_table_css(light), _auto_css(light), _uploader_css(light),
        _no_dim_css(),
        _skeleton_css(base),
        _range_css(base),
        _metric_hover("[data-testid='stTabPanel']", base),
        # the same neutral rules for the whole app (sidebar, KPI bar, banner); mode decides dark or light
        _rules("[data-testid='stApp']", base, panel=False),
        f"[data-testid='stApp']{{background:{base['bg']};color:{base['ink']};}}",
        f"[data-testid='stSidebar'],[data-testid='stSidebar'] > div{{background:{base['panel']} !important;}}",
        f"[data-testid='stHeader']{{background:{rgba(base['bg'], 0.85)};}}",
        # tab strip: selected tab in the accent colour
        f"[data-testid='stApp'] button[role='tab'][aria-selected='true']{{color:{base['accent']};}}",
        f"[data-testid='stTabs'] [data-baseweb='tab-highlight']{{background-color:{base['accent']};}}",
    ]
    if mode == ADAPTIVE:
        for p in TAB_PALETTES:
            parts.append(_rules(f"[data-testid='stTabPanel']:has(.{p['marker']})", p, panel=True))
            parts.append(_metric_hover(f"[data-testid='stTabPanel']:has(.{p['marker']})", p))
    if light:
        parts.append(f"[data-testid='stSidebar'] *{{color:{base['ink']};}}")
        parts.append(f":root{{--bg:{LIGHT_BG};--card-bg:{LIGHT_CARD};--card-elevated:{LIGHT_ELEV};--text-primary:{LIGHT_INK};"
                     f"--text-muted:{LIGHT_MUTED};--border:{LIGHT_BORDER};}}")
    return "<style>\n" + "\n".join(parts) + "\n</style>"


def banner_html(title: str, subtitle: str = "") -> str:
    sub = f'<div class="cws-sub">{subtitle}</div>' if subtitle else ""
    return f'<div class="cws-banner"><div class="cws-title">{title}</div>{sub}</div>'
