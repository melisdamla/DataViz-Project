"""Export the real LangGraph topology as Mermaid and a locally rendered PNG."""
from math import atan2, cos, sin
from pathlib import Path

from langchain_core.tools import StructuredTool
from PIL import Image, ImageDraw, ImageFont

from agent import ROOT, build_react, with_memory
from mcp_eco2mix_server import (
    co2_monthly, compare_periods, consumption_monthly, forecast_accuracy, production_mix, seasonal_peaks,
)

ASSETS = ROOT / "assets"


def paint_graph(draw, graph, positions, font):
    """Place nodes on a fixed grid and draw each edge returned by get_graph."""
    for edge in graph.edges:
        x, y = positions[edge.source]
        tx, ty = positions[edge.target]
        angle = atan2(ty - y, tx - x)
        dx, dy = cos(angle), sin(angle)
        # Offset opposite edges so the ReAct return path remains visible.
        parallel = any(e.source == edge.target and e.target == edge.source for e in graph.edges)
        offset = 13 if parallel else 0
        radius = min(95 / max(abs(dx), 0.001), 23 / max(abs(dy), 0.001))
        start = (x + radius * dx - offset * dy, y + radius * dy + offset * dx)
        end = (tx - radius * dx - offset * dy, ty - radius * dy + offset * dx)
        color = "#176C66" if edge.conditional else "#405766"
        if edge.conditional:
            for index in range(0, 20, 2):
                draw.line(tuple(start[k] + (end[k] - start[k]) * index / 20 for k in range(2))
                          + tuple(start[k] + (end[k] - start[k]) * (index + 1) / 20 for k in range(2)),
                          fill=color, width=3)
        else:
            draw.line((*start, *end), fill=color, width=3)
        draw.polygon([end, (end[0] - 12 * dx + 7 * dy, end[1] - 12 * dy - 7 * dx),
                      (end[0] - 12 * dx - 7 * dy, end[1] - 12 * dy + 7 * dx)], fill=color)
        if edge.data:
            mx, my = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            label = str(edge.data).replace("_", " ")
            box = draw.textbbox((mx, my), label, font=font, anchor="mm")
            draw.rectangle((box[0]-5, box[1]-4, box[2]+5, box[3]+4), fill="#F4F8FA")
            draw.text((mx, my), label, font=font, fill=color, anchor="mm")

    for node in graph.nodes:
        x, y = positions[node]
        draw.rounded_rectangle((x-95, y-23, x+95, y+23), radius=12, fill="white",
                               outline="#A3B8C4", width=2)
        draw.text((x, y), node, font=font, fill="#173744", anchor="mm")


def main():
    tools = [StructuredTool.from_function(fn) for fn in (
        compare_periods, consumption_monthly, co2_monthly, forecast_accuracy, production_mix, seasonal_peaks,
    )]
    # Même constructeur et mêmes fonctions que le ReAct exécuté via MCP.
    outer, inner = with_memory.get_graph(), build_react(tools).get_graph()
    for name, graph in [("workflow", outer), ("react", inner)]:
        (ASSETS / f"langgraph_{name}.mmd").write_text(graph.draw_mermaid(), encoding="utf-8")

    image = Image.new("RGB", (1560, 820), "#F4F8FA")
    draw = ImageDraw.Draw(image)
    windows_font = Path("C:/Windows/Fonts/segoeui.ttf")
    font_path = str(windows_font) if windows_font.is_file() else "DejaVuSans.ttf"
    title, heading, label = [ImageFont.truetype(font_path, size) for size in (44, 29, 20)]
    draw.text((40, 30), "ÉCO₂mix · Architecture LangGraph", font=title, fill="#173744")
    draw.text((40, 115), "Graphe de contrôle", font=heading, fill="#173744")
    draw.text((945, 115), "ReAct dans analyse", font=heading, fill="#173744")
    draw.line((900, 112, 900, 735), fill="#A3B8C4", width=2)
    paint_graph(draw, outer, {"__start__": (440, 190), "guard_input": (440, 280),
                "refus": (130, 490), "analyse": (365, 425), "clarification": (780, 490),
                "visualisation": (585, 540), "__end__": (445, 695)}, label)
    paint_graph(draw, inner, {"__start__": (1120, 190), "agent": (1120, 320),
                "tools": (1400, 320), "__end__": (1230, 570)}, label)
    draw.text((40, 770), "Flèches pointillées : transitions conditionnelles · Source : get_graph()",
              font=label, fill="#405766")
    image.save(ASSETS / "langgraph_architecture.png")


if __name__ == "__main__":
    main()
