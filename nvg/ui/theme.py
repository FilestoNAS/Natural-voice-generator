"""All UI styling: the Gradio theme, custom CSS and small browser scripts.

Fonts come from the system (Segoe UI on Windows) so the app makes no requests to
online font services and works fully offline.
"""

from __future__ import annotations

import gradio as gr

FONT_STACK = ("Inter", "Segoe UI Variable Text", "Segoe UI", "system-ui", "sans-serif")
MONO_STACK = ("JetBrains Mono", "Cascadia Code", "Consolas", "monospace")


def build_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.violet,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
        font=FONT_STACK,
        font_mono=MONO_STACK,
    ).set(
        body_background_fill="#f6f7fb",
        body_background_fill_dark="#0b0f1a",
        block_background_fill="#ffffff",
        block_background_fill_dark="#121829",
        block_border_width="1px",
        block_border_color="#e6e8f0",
        block_border_color_dark="#1f2740",
        block_shadow="0 1px 2px rgba(16,24,40,.04), 0 4px 16px rgba(16,24,40,.04)",
        block_shadow_dark="0 1px 2px rgba(0,0,0,.4)",
        block_radius="16px",
        block_label_text_weight="600",
        block_title_text_weight="600",
        input_background_fill="#f9fafc",
        input_background_fill_dark="#0f1524",
        input_border_color="#e2e5ee",
        input_border_color_dark="#243050",
        input_radius="12px",
        button_large_radius="14px",
        button_primary_background_fill="linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%)",
        button_primary_background_fill_hover_dark=(
            "linear-gradient(135deg, #818cf8 0%, #a78bfa 100%)"
        ),
        button_primary_text_color="#ffffff",
        button_primary_shadow="0 6px 20px rgba(99,102,241,.35)",
        button_secondary_background_fill="#eef0f7",
        button_secondary_background_fill_dark="#1a2238",
        slider_color="#6366f1",
        slider_color_dark="#818cf8",
    )


CSS = """
/* ---------- layout ---------- */
.gradio-container { max-width: 1440px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* ---------- header ---------- */
.nvg-header { display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding: 18px 22px; border-radius: 20px;
  background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
  color: #fff; box-shadow: 0 10px 30px rgba(79,70,229,.25); }
.nvg-header, .nvg-header * { color: #fff !important; }
#dark-btn { align-self: center; max-height: 48px; font-size: 1.2rem; }
.nvg-brand { display: flex; align-items: center; gap: 14px; }
.nvg-logo { width: 44px; height: 44px; border-radius: 14px; display: grid;
  place-items: center; font-size: 24px; background: rgba(255,255,255,.18);
  backdrop-filter: blur(6px); }
.nvg-title { font-size: 1.35rem; font-weight: 700; letter-spacing: -.01em; margin: 0; }
.nvg-subtitle { opacity: .85; font-size: .9rem; margin: 2px 0 0; }
.nvg-chips { display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; }
.nvg-chip { display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px;
  border-radius: 999px; background: rgba(255,255,255,.16); font-size: .82rem;
  font-weight: 500; white-space: nowrap; }
.nvg-dot { width: 8px; height: 8px; border-radius: 50%; background: #34d399; }
.nvg-dot.warn { background: #fbbf24; } .nvg-dot.bad { background: #f87171; }

/* ---------- banners ---------- */
.nvg-banner { display: flex; gap: 12px; align-items: flex-start; padding: 12px 16px;
  border-radius: 14px; font-size: .92rem; border: 1px solid; }
.nvg-banner.warn { background: #fffbeb; border-color: #fde68a; color: #92400e; }
.nvg-banner.bad { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
.nvg-banner.info { background: #eef2ff; border-color: #c7d2fe; color: #3730a3; }
.dark .nvg-banner.warn { background: #2a2110; border-color: #5c4511; color: #fcd34d; }
.dark .nvg-banner.bad { background: #2a1414; border-color: #5f1d1d; color: #fca5a5; }
.dark .nvg-banner.info { background: #161b36; border-color: #2e3a7a; color: #c7d2fe; }
.nvg-banner code { font-size: .85em; }

/* ---------- tabs ---------- */
.nvg-tabs > .tab-wrapper button, .nvg-tabs button[role="tab"] { font-weight: 600;
  font-size: 1rem; padding: 10px 18px; }

/* ---------- pill radios (filters, language, format) ---------- */
.nvg-pills .wrap { gap: 8px !important; }
.nvg-pills label { border-radius: 999px !important; padding: 6px 14px !important;
  border: 1px solid var(--border-color-primary) !important; cursor: pointer;
  transition: all .15s ease; background: var(--background-fill-primary) !important; }
.nvg-pills label:hover { border-color: #818cf8 !important; }
.nvg-pills label.selected, .nvg-pills label:has(input:checked) {
  background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; color: #fff !important;
  border-color: transparent !important; box-shadow: 0 4px 12px rgba(99,102,241,.3); }
.nvg-pills input[type="radio"] { display: none; }

/* ---------- voice cards ---------- */
#voice-grid .wrap { display: grid !important;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 12px !important; }
#voice-grid label { display: flex !important; flex-direction: column; align-items: flex-start;
  gap: 4px; padding: 16px !important; min-height: 92px; border-radius: 16px !important;
  border: 1px solid var(--border-color-primary) !important; cursor: pointer;
  background: var(--background-fill-primary) !important; white-space: pre-line;
  font-weight: 600; line-height: 1.35; transition: transform .12s ease, box-shadow .12s ease; }
#voice-grid label:hover { transform: translateY(-2px);
  box-shadow: 0 8px 24px rgba(16,24,40,.08); border-color: #a5b4fc !important; }
#voice-grid label.selected, #voice-grid label:has(input:checked) {
  border: 2px solid #6366f1 !important; box-shadow: 0 8px 28px rgba(99,102,241,.25);
  background: linear-gradient(180deg, rgba(99,102,241,.08), rgba(139,92,246,.03)) !important; }
#voice-grid input[type="radio"] { display: none; }
#voice-grid label span::first-line { font-size: 1.02rem; }
.nvg-empty { padding: 28px; text-align: center; border: 2px dashed var(--border-color-primary);
  border-radius: 16px; color: var(--body-text-color-subdued); }

/* ---------- character panel ---------- */
.nvg-char { display: flex; gap: 14px; align-items: center; }
.nvg-avatar { width: 56px; height: 56px; border-radius: 18px; display: grid;
  place-items: center; font-size: 28px; flex-shrink: 0;
  background: linear-gradient(135deg, #e0e7ff, #f5d0fe); }
.dark .nvg-avatar { background: linear-gradient(135deg, #312e81, #701a75); }
.nvg-char h3 { margin: 0; font-size: 1.15rem; }
.nvg-char p { margin: 2px 0 0; color: var(--body-text-color-subdued); font-size: .9rem; }
.nvg-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.nvg-tag { padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 500;
  background: #eef2ff; color: #4338ca; }
.dark .nvg-tag { background: #1e2550; color: #c7d2fe; }
.nvg-tag.guard { background: #fef3c7; color: #92400e; }
.dark .nvg-tag.guard { background: #3a2c0d; color: #fcd34d; }
.nvg-tag.muted { background: var(--background-fill-secondary);
  color: var(--body-text-color-subdued); }
.nvg-warn-list { margin: 10px 0 0; padding-left: 18px; color: #b45309; font-size: .85rem; }

/* ---------- generate button ---------- */
#generate-btn { min-height: 54px; font-size: 1.05rem; font-weight: 700; }
.nvg-version { margin: 2px 0 0; font-size: .75rem; opacity: .65;
  font-family: ui-monospace, Consolas, monospace; }
.nvg-rec { color: #dc2626; font-weight: 600; padding: 4px 2px; }
.nvg-sounds { font-size: .85rem; }
.nvg-sounds.empty { color: var(--body-text-color-subdued); }
.nvg-sounds div { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.nvg-sounds span { padding: 2px 10px; border-radius: 999px;
  background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary); }
.nvg-queue { border: 1px solid var(--color-accent); border-radius: 10px;
  padding: 10px 14px; display: flex; flex-direction: column; gap: 4px; }
.nvg-queue.done { border-color: #16a34a; }
.nvg-queue span, .nvg-queue small { color: var(--body-text-color-subdued); }
.nvg-clip { font-size: .85rem; padding: 6px 10px; border-radius: 8px; }
.nvg-clip.ok { color: #047857; background: rgba(16,185,129,.10); }
.nvg-clip.warn { color: #b45309; background: rgba(245,158,11,.12); }
.nvg-hint-left { font-size: .8rem; color: var(--body-text-color-subdued); }
.nvg-folder-row { align-items: flex-end !important; flex-wrap: wrap; }
.nvg-hint { font-size: .8rem; color: var(--body-text-color-subdued); text-align: right; }

/* ---------- Whisper check result ---------- */
.nvg-verify { padding: 10px 14px; border-radius: 12px; font-size: .9rem; display: flex;
  flex-direction: column; gap: 2px; border: 1px solid; }
.nvg-verify span { font-size: .8rem; opacity: .8; }
.nvg-verify.ok { background: #ecfdf5; border-color: #a7f3d0; color: #065f46; }
.nvg-verify.warn { background: #fffbeb; border-color: #fde68a; color: #92400e; }
.dark .nvg-verify.ok { background: #0b2a20; border-color: #14532d; color: #6ee7b7; }
.dark .nvg-verify.warn { background: #2a2110; border-color: #5c4511; color: #fcd34d; }

/* ---------- batch: stats + progress ---------- */
.nvg-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px; }
.nvg-stat { padding: 14px 16px; border-radius: 14px; border: 1px solid var(--border-color-primary);
  background: var(--background-fill-primary); }
.nvg-stat b { display: block; font-size: 1.6rem; line-height: 1.1; }
.nvg-stat span { font-size: .82rem; color: var(--body-text-color-subdued); }
.nvg-stat.ok b { color: #059669; } .nvg-stat.err b { color: #dc2626; }
.nvg-stat.todo b { color: #4f46e5; } .nvg-stat.skip b { color: #64748b; }
.nvg-problems { margin-top: 12px; max-height: 180px; overflow: auto; font-size: .86rem;
  padding: 10px 14px; border-radius: 12px; background: var(--background-fill-secondary); }
.nvg-problems li { margin: 2px 0; }
.nvg-progress { padding: 16px; border-radius: 16px; border: 1px solid var(--border-color-primary);
  background: var(--background-fill-primary); }
.nvg-progress-top { display: flex; justify-content: space-between; font-weight: 600;
  margin-bottom: 10px; }
.nvg-bar { height: 12px; border-radius: 999px; background: var(--background-fill-secondary);
  overflow: hidden; }
.nvg-bar > div { height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, #6366f1, #8b5cf6, #ec4899);
  transition: width .4s ease; }
.nvg-progress-sub { margin-top: 8px; font-size: .85rem; color: var(--body-text-color-subdued); }
.nvg-dropzone .wrap { min-height: 150px; }

/* ---------- status colors in the live table ---------- */
#batch-table, #batch-table * { font-family: inherit !important; font-size: .9rem; }
.nvg-status-done { color: #059669; font-weight: 600; }
.nvg-status-error { color: #dc2626; font-weight: 600; }
.nvg-status-skipped { color: #64748b; }
"""

#: Runs once in the page head: saved light/dark choice and Ctrl+Enter to generate.
HEAD = """
<script>
(function () {
  const saved = localStorage.getItem("nvg-theme");
  const apply = () => {
    if (saved === "dark") document.body.classList.add("dark");
    if (saved === "light") document.body.classList.remove("dark");
  };
  if (document.body) apply(); else document.addEventListener("DOMContentLoaded", apply);
  document.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      const btn = document.querySelector("#generate-btn");
      if (btn && document.activeElement && document.activeElement.closest("#studio-text")) {
        e.preventDefault(); btn.click();
      }
    }
  });
})();
</script>
"""

#: Attached to the header's light/dark button.
TOGGLE_DARK_JS = """
() => {
  const dark = document.body.classList.toggle("dark");
  localStorage.setItem("nvg-theme", dark ? "dark" : "light");
}
"""


def status_cell_style(value: object) -> str:
    """Inline style for a status cell in the batch table (pandas Styler)."""
    text = str(value).lower()
    if text in ("done", "already done", "reused"):
        return "color: #059669; font-weight: 600"
    if text.startswith("error"):
        return "color: #dc2626; font-weight: 600"
    if text.startswith("skipped"):
        return "color: #64748b"
    if text.startswith("listen"):
        return "color: #d97706; font-weight: 600"
    if text.startswith("ok") or text == "checked ok":
        return "color: #059669"
    if text.startswith("generating"):
        return "color: #6366f1; font-weight: 600"
    return ""
