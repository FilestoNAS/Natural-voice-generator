"""Assemble the Gradio app: header, banners and the two tabs."""

from __future__ import annotations

import gradio as gr

from nvg.ui import html
from nvg.ui.batch_tab import build_batch_tab
from nvg.ui.context import AppContext
from nvg.ui.studio_tab import build_studio_tab
from nvg.ui.theme import CSS, HEAD, TOGGLE_DARK_JS, build_theme


def build_app(ctx: AppContext) -> gr.Blocks:
    with gr.Blocks(
        title="Natural Voice Generator", fill_width=True, analytics_enabled=False
    ) as demo:
        with gr.Row(equal_height=False):
            header = gr.HTML(html.header(ctx), scale=12)
            dark_btn = gr.Button(
                "🌓", scale=0, min_width=52, size="sm", variant="secondary", elem_id="dark-btn"
            )
        banners = gr.HTML(html.banners(ctx))
        with gr.Tabs(elem_classes="nvg-tabs"):
            with gr.Tab("🎙️ Voice Studio"):
                studio = build_studio_tab(ctx, refresh_shell=[header, banners])
            with gr.Tab("📊 Excel Batch"):
                build_batch_tab(ctx)
        dark_btn.click(None, js=TOGGLE_DARK_JS)
        demo.load(
            studio.restore,
            studio.last_choice,
            studio.restore_outputs,
            show_progress="hidden",
        )
    demo.queue(default_concurrency_limit=1)
    return demo


def launch_kwargs(ctx: AppContext) -> dict:
    """Arguments for demo.launch(); Gradio 6 takes theme/css/head here."""
    return {
        "server_name": ctx.settings.ui.host,
        "server_port": ctx.settings.ui.port,
        "theme": build_theme(),
        "css": CSS,
        "head": HEAD,
        "allowed_paths": [str(ctx.settings.voices_dir), str(ctx.settings.output_dir)],
        "footer_links": [],
    }
