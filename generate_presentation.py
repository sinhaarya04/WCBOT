"""
generate_presentation.py -- Build a demo-ready .pptx for WC2026 GenAI Chatbot.

Usage:
    .venv/bin/python generate_presentation.py
"""

import json
import pathlib

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parent
ASSETS = ROOT / "slides_assets"
ASSETS.mkdir(exist_ok=True)
OUTPUT = ROOT / "WC2026_GenAI_Chatbot_Presentation.pptx"

# ---------------------------------------------------------------------------
# Load data & run bracket
# ---------------------------------------------------------------------------
print("Loading data...")
teams_data = json.loads((ROOT / "teams.json").read_text())
matches_data = json.loads((ROOT / "matches.json").read_text())

from src.bracket_generator import BracketGenerator, heuristic_predict

gen = BracketGenerator(
    predict_fn=lambda a, b: heuristic_predict(a, b, teams_data),
    teams_data=teams_data,
    matches_data=matches_data,
)
bracket = gen.generate_full_bracket()
champ = bracket["champion"]
print(f"Bracket generated. Champion: {champ}")

# WC summary
wc_summary_path = ROOT / "data" / "world_cup_summary.csv"
wc_summary = pd.read_csv(wc_summary_path) if wc_summary_path.exists() else None
wc_champions = wc_summary["Champion"].value_counts().to_dict() if wc_summary is not None and "Champion" in wc_summary.columns else {}

# ---------------------------------------------------------------------------
# Generate chart images
# ---------------------------------------------------------------------------
print("Generating charts...")

def save_fig(fig, name, width=1200, height=700):
    path = str(ASSETS / name)
    fig.write_image(path, width=width, height=height, scale=2)
    print(f"  Saved {name}")
    return path

# 1. Group Standings
groups_rows = []
for grp in "ABCDEFGHIJKL":
    for row in bracket["standings"][grp]:
        groups_rows.append({
            "Group": f"Group {grp}", "Team": row["team"]["name"],
            "Points": row["points"], "Rank": row["rank"],
        })
groups_df = pd.DataFrame(groups_rows)
groups_df["Status"] = groups_df["Rank"].apply(
    lambda r: "Qualified (Top 2)" if r <= 2 else ("3rd Place" if r == 3 else "Eliminated"))

fig1 = px.bar(groups_df, x="Team", y="Points", color="Status",
    facet_col="Group", facet_col_wrap=4,
    color_discrete_map={"Qualified (Top 2)": "#16A34A", "3rd Place": "#EAB308", "Eliminated": "#DC2626"},
    title="Predicted Group Standings", height=800)
fig1.update_xaxes(tickangle=45, tickfont_size=7)
fig1.update_layout(showlegend=True, font=dict(size=11, color="#333"),
                   plot_bgcolor="white", paper_bgcolor="white")
save_fig(fig1, "fig_group_standings.png", 1400, 900)

# 2. Champion's Path
round_labels = {"r32": "Round of 32", "r16": "Round of 16", "qf": "Quarter-Final",
                "sf": "Semi-Final", "third": "3rd Place", "final": "FINAL"}
ko_df = pd.DataFrame(bracket["knockouts"])
ko_df = ko_df[ko_df["home_team"].notna()]
champ_matches = ko_df[ko_df["winner"] == champ].copy()
champ_matches["label"] = champ_matches.apply(
    lambda r: f"{r['home_team']} {r['home_score']}-{r['away_score']} {r['away_team']}", axis=1)

fig2 = go.Figure(go.Funnel(
    y=[round_labels.get(r, r) for r in champ_matches["round"]],
    x=[1] * len(champ_matches), text=champ_matches["label"],
    textposition="inside", textinfo="text",
    marker_color=["#2563EB", "#16A34A", "#EAB308", "#EA580C", "#DC2626", "#7C3AED"][:len(champ_matches)],
))
fig2.update_layout(title=f"{champ}'s Path to the Championship", height=500,
                   showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                   font=dict(color="#333"))
save_fig(fig2, "fig_champion_path.png", 1000, 600)

# 3. Factor Breakdown
explain_rows = []
for t in teams_data:
    seed = t["seed"]; strength = (49 - seed) / 48.0
    wc_titles = wc_champions.get(t["name"], 0)
    pot_score = (5 - t["pot"]) / 4.0
    explain_rows.append({
        "Team": t["name"], "Seed Strength": round(strength * 0.5, 3),
        "WC Titles Score": round(0.3 * min(wc_titles / 5, 1), 3),
        "Pot Score": round(0.2 * pot_score, 3),
        "Composite": round(0.5 * strength + 0.3 * min(wc_titles / 5, 1) + 0.2 * pot_score, 3),
    })
explain_df = pd.DataFrame(explain_rows).sort_values("Composite", ascending=False).head(16)

fig3 = go.Figure()
fig3.add_trace(go.Bar(y=explain_df["Team"], x=explain_df["Seed Strength"],
    name="FIFA Seed (50%)", orientation="h", marker_color="#2563EB"))
fig3.add_trace(go.Bar(y=explain_df["Team"], x=explain_df["WC Titles Score"],
    name="WC Titles (30%)", orientation="h", marker_color="#EAB308"))
fig3.add_trace(go.Bar(y=explain_df["Team"], x=explain_df["Pot Score"],
    name="Pot Tier (20%)", orientation="h", marker_color="#16A34A"))
fig3.update_layout(title="What Drives Our Predictions: Factor Breakdown (Top 16)",
    barmode="stack", height=550, xaxis_title="Composite Score",
    yaxis=dict(autorange="reversed"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    plot_bgcolor="white", paper_bgcolor="white", font=dict(color="#333"))
save_fig(fig3, "fig_factor_breakdown.png", 1100, 650)

# 4. Architecture (matplotlib)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig5, ax = plt.subplots(1, 1, figsize=(14, 4.5))
ax.set_xlim(0, 14); ax.set_ylim(0, 5); ax.axis("off")

boxes = [
    (0.3, 2.2, "Historical Data\n(WC 1930-2022,\nEuro, Nations Lg)", "#2563EB"),
    (3.0, 2.2, "Document\nCreation\n(1,664 docs)", "#16A34A"),
    (5.7, 2.2, "Embeddings\n(text-embedding\n-3-small)", "#EAB308"),
    (8.4, 2.2, "FAISS\nVector Store", "#EA580C"),
    (11.1, 2.2, "LangGraph\nReAct Agent\n(GPT-4o-mini)", "#7C3AED"),
    (11.1, 0.3, "4 Tools:\nSearch, H2H,\nPredict, Bracket", "#0D9488"),
]
for x, y, text, color in boxes:
    rect = mpatches.FancyBboxPatch((x, y), 2.3, 1.7, boxstyle="round,pad=0.15",
        facecolor=color, edgecolor="#E5E7EB", linewidth=1.5, alpha=0.85)
    ax.add_patch(rect)
    ax.text(x + 1.15, y + 0.85, text, ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="white", linespacing=1.3)
for i in range(4):
    ax.annotate("", xy=(boxes[i+1][0], 3.05), xytext=(boxes[i][0]+2.3, 3.05),
        arrowprops=dict(arrowstyle="-|>", color="#6B7280", lw=2))
ax.annotate("", xy=(12.25, 2.2), xytext=(12.25, 1.6),
    arrowprops=dict(arrowstyle="<->", color="#6B7280", lw=2))
ax.set_title("System Architecture", fontsize=15, fontweight="bold", color="#333", pad=15)
fig5.savefig(str(ASSETS / "fig_architecture.png"), dpi=200, bbox_inches="tight",
             facecolor="white", edgecolor="none")
plt.close(fig5)
print("  Saved fig_architecture.png")


# ---------------------------------------------------------------------------
# Build PPTX — Clean White Theme, Text-Heavy
# ---------------------------------------------------------------------------
print("\nBuilding presentation...")
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

WHITE_BG = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_COLOR = RGBColor(0x33, 0x33, 0x33)
HEADING_COLOR = RGBColor(0x1A, 0x1A, 0x1A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x16, 0xA3, 0x4A)
MUTED = RGBColor(0x6B, 0x72, 0x80)
LIGHT_BG = RGBColor(0xF3, 0xF4, 0xF6)


def add_text(slide, left, top, width, height, text, size=18,
             bold=False, color=TEXT_COLOR, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = text
    p.font.size = Pt(size); p.font.bold = bold; p.font.color.rgb = color
    p.alignment = align
    return tf


def add_bullets(slide, left, top, width, height, items, size=16, color=TEXT_COLOR, spacing=10):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item; p.font.size = Pt(size); p.font.color.rgb = color
        p.space_after = Pt(spacing)


def add_img(slide, path, left, top, width=None, height=None):
    kwargs = {}
    if width: kwargs["width"] = Inches(width)
    if height: kwargs["height"] = Inches(height)
    slide.shapes.add_picture(path, Inches(left), Inches(top), **kwargs)


def placeholder_box(slide, left, top, width, height, label):
    """Gray box with label for screenshot placeholder."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT_BG
    shape.line.color.rgb = RGBColor(0xD1, 0xD5, 0xDB); shape.line.width = Pt(1)
    tf = shape.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = label
    p.font.size = Pt(12); p.font.color.rgb = MUTED; p.alignment = PP_ALIGN.CENTER


def blue_line(slide, top):
    """Thin blue accent line under heading."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
        Inches(0.8), Inches(top), Inches(3), Inches(0.05))
    shape.fill.solid(); shape.fill.fore_color.rgb = BLUE
    shape.line.fill.background()


# ========== SLIDE 1: Title ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 1, 2.0, 11, 1.5, "World Cup 2026\nGenAI Chatbot",
         size=48, bold=True, color=HEADING_COLOR, align=PP_ALIGN.CENTER)
add_text(slide, 1, 4.0, 11, 0.6, "Track 1: Match Predictor & Analyst",
         size=24, color=BLUE, align=PP_ALIGN.CENTER)
add_text(slide, 1, 5.0, 11, 0.8,
         "An AI-powered system that answers World Cup questions, predicts match outcomes,\n"
         "and generates complete tournament brackets using RAG and LLM reasoning.",
         size=16, color=MUTED, align=PP_ALIGN.CENTER)
add_text(slide, 1, 6.3, 11, 0.5, "GenAI Hackathon  |  June 2026",
         size=14, color=MUTED, align=PP_ALIGN.CENTER)

# ========== SLIDE 2: Problem ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.4, 6, 0.7, "Why This Project?", size=36, bold=True, color=HEADING_COLOR)
blue_line(slide, 1.1)

add_bullets(slide, 0.8, 1.5, 5.5, 5, [
    "The 2026 FIFA World Cup is the first with 48 teams — up from 32.",
    "12 groups, 104 total matches, hosted across 3 countries (USA, Canada, Mexico).",
    "No existing tool predicts the full tournament bracket with AI reasoning.",
    "Fans and analysts want more than just rankings — they want explanations.",
    "We built an end-to-end AI system that can:",
    "   - Answer any question about WC history (1930-2022)",
    "   - Predict any match with structured reasoning",
    "   - Simulate the entire 104-match tournament",
    "   - Compare different prediction strategies side by side",
    "   - Explain why it makes each prediction",
], size=16, spacing=8)

add_text(slide, 7.5, 0.4, 5, 0.7, "Tech Stack", size=28, bold=True, color=HEADING_COLOR)
add_bullets(slide, 7.5, 1.5, 5, 5.5, [
    "LLM: OpenAI GPT-4o-mini (cheapest, fast)",
    "Embeddings: text-embedding-3-small",
    "Vector Database: FAISS (local, no cloud)",
    "Agent Framework: LangChain + LangGraph",
    "Agent Type: ReAct with 4 custom tools",
    "Visualizations: Plotly + ipywidgets",
    "Data: 1,664 documents from 7 sources",
    "All runs in a single Jupyter notebook",
], size=15, spacing=8)

# ========== SLIDE 3: Architecture ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.3, 11, 0.7, "How It Works: System Architecture",
         size=32, bold=True, color=HEADING_COLOR)
blue_line(slide, 0.95)
add_img(slide, str(ASSETS / "fig_architecture.png"), 0.5, 1.3, width=12.3)

add_text(slide, 0.8, 5.0, 12, 1.5,
    "Data flows left to right: historical match data is converted into documents, "
    "embedded with OpenAI's text-embedding-3-small model, and stored in a FAISS vector index. "
    "The LangGraph ReAct agent receives user queries and decides which of 4 tools to use: "
    "historical search (RAG retrieval), head-to-head comparison, match prediction, or full bracket generation. "
    "The agent maintains conversation memory across turns, so follow-up questions work naturally.",
    size=14, color=TEXT_COLOR)

# ========== SLIDE 4: Data Pipeline ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.4, 11, 0.7, "Data Pipeline: 1,664 Documents from 7 Sources",
         size=32, bold=True, color=HEADING_COLOR)
blue_line(slide, 1.05)

add_text(slide, 0.8, 1.4, 11, 0.8,
    "We collected match-level data from every FIFA World Cup (1930-2022), "
    "UEFA Euro (2016-2024), and UEFA Nations League (2023-2025). Each record is "
    "converted into a natural-language document with metadata (year, teams, round, venue) "
    "and embedded into a FAISS index for fast similarity search.",
    size=15, color=TEXT_COLOR)

sources = [
    ("Source", "Records", "What It Contains"),
    ("World Cup Matches", "964", "Every match from 1930-2022 with scores, venues, scorers, and xG data"),
    ("Nations League", "356", "UEFA Nations League matches 2023-2025 with group standings"),
    ("Euro Matches", "153", "UEFA European Championship matches 2016-2024"),
    ("WC 2026 Fixtures", "104", "All scheduled matches for the 2026 tournament"),
    ("WC 2026 Teams", "48", "Team profiles with FIFA seeds, pots, and group assignments"),
    ("WC Summaries", "22", "Tournament-level stats: champion, runner-up, top scorer, attendance"),
    ("Euro Summaries", "17", "Championship summaries per tournament year"),
]
tbl = slide.shapes.add_table(len(sources), 3, Inches(0.8), Inches(2.8), Inches(11.5), Inches(4.2))
table = tbl.table
table.columns[0].width = Inches(2.5)
table.columns[1].width = Inches(1.2)
table.columns[2].width = Inches(7.8)
for ri, row in enumerate(sources):
    for ci, val in enumerate(row):
        cell = table.cell(ri, ci); cell.text = val
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(13)
            p.font.color.rgb = TEXT_COLOR if ri > 0 else HEADING_COLOR
            p.font.bold = ri == 0
        cell.fill.solid()
        cell.fill.fore_color.rgb = WHITE_BG if ri % 2 == 1 else LIGHT_BG

# ========== SLIDE 5: RAG Q&A ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.4, 11, 0.7, "Feature 1: Historical Q&A with RAG",
         size=32, bold=True, color=HEADING_COLOR)
blue_line(slide, 1.05)

add_text(slide, 0.8, 1.4, 6, 1.2,
    "The agent uses Retrieval-Augmented Generation to answer questions about World Cup history. "
    "It searches the FAISS index for relevant documents, then uses GPT-4o-mini to synthesize an answer "
    "grounded in the retrieved evidence. It supports follow-up questions using conversation memory, "
    "so asking 'Who scored in that match?' after asking about a specific game works correctly.",
    size=15, color=TEXT_COLOR)

add_text(slide, 0.8, 3.0, 6, 0.5, "Example questions we tested:", size=16, bold=True, color=HEADING_COLOR)
add_bullets(slide, 0.8, 3.5, 6, 3, [
    "How many times has Brazil won the World Cup? (factual)",
    "Tell me about the 2014 Brazil vs Germany semi-final (specific match)",
    "Who scored the goals in that match? (follow-up, tests memory)",
    "What was the biggest upset in the 2022 World Cup? (analytical)",
    "How did Spain perform in Euro 2024? (cross-dataset)",
], size=14, spacing=8)

placeholder_box(slide, 7.2, 1.3, 5.5, 5.5, "INSERT SCREENSHOT:\nRAG Q&A output from notebook\n(Cells 17-18)")

# ========== SLIDE 6: Match Predictions ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.4, 11, 0.7, "Feature 2: Structured Match Predictions",
         size=32, bold=True, color=HEADING_COLOR)
blue_line(slide, 1.05)

add_text(slide, 0.8, 1.4, 5.5, 2.5,
    "When asked to predict a match, the agent retrieves head-to-head historical data "
    "and generates a structured prediction that includes:\n\n"
    "  - Predicted score (e.g., Argentina 2-1 Brazil)\n"
    "  - Winner and confidence level\n"
    "  - Key factors that influenced the prediction\n"
    "  - Stated limitations and uncertainties\n\n"
    "This structure makes predictions transparent and reviewable, "
    "not just a black-box answer. The agent explains its reasoning "
    "so users understand what data drove the prediction.",
    size=15, color=TEXT_COLOR)

placeholder_box(slide, 7, 1.3, 5.8, 5.5, "INSERT SCREENSHOT:\nMatch prediction output\n(Cell 23: Argentina vs Brazil)")

# ========== SLIDE 7: Bracket Generation ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.5, 0.2, 12, 0.6, f"Feature 3: Full 104-Match Bracket  —  Champion: {champ}",
         size=30, bold=True, color=HEADING_COLOR, align=PP_ALIGN.CENTER)
add_img(slide, str(ASSETS / "fig_group_standings.png"), 0.2, 1.0, width=6.4)
add_img(slide, str(ASSETS / "fig_champion_path.png"), 6.8, 1.0, width=6.2)

add_text(slide, 0.5, 5.8, 12, 1.2,
    "The bracket generator simulates all 72 group matches, computes FIFA-rules standings (points, goal difference, "
    "goals scored), ranks the 12 third-place teams, solves the third-place-to-R32 slot assignment using a "
    "backtracking algorithm, then simulates all 32 knockout matches through the Final. "
    "The prediction function is pluggable — we run it with both a heuristic (seed-based) and an LLM (GPT-4o-mini).",
    size=13, color=TEXT_COLOR)

# ========== SLIDE 8: Multi-Scenario Comparison ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.4, 11, 0.7, "Feature 4: Multi-Scenario Comparison",
         size=32, bold=True, color=HEADING_COLOR)
blue_line(slide, 1.05)

add_text(slide, 0.8, 1.4, 5.5, 3,
    "We run the same 104-match bracket with two different prediction strategies "
    "and compare their results:\n\n"
    "Heuristic Strategy:\n"
    "  Uses only FIFA seed rankings. Lower seed = stronger team.\n"
    "  No API calls, runs instantly. Deterministic.\n\n"
    "AI Strategy (GPT-4o-mini):\n"
    "  LLM reasons about each match considering team strength,\n"
    "  historical performance, and tournament context.\n"
    "  Returns score, winner, confidence, and reasoning.\n\n"
    "This comparison lets us see where simple rules agree with\n"
    "AI reasoning, and where the AI picks different outcomes.\n"
    "It also highlights the value of LLM-based prediction.",
    size=14, color=TEXT_COLOR)

placeholder_box(slide, 7, 1.3, 5.8, 3, "INSERT SCREENSHOT:\nComparison table output\n(Cell 34: agreement stats + differ table)")

add_text(slide, 7, 4.6, 5.8, 0.5, "Knockout Stage Differences:", size=16, bold=True, color=HEADING_COLOR)
add_bullets(slide, 7, 5.2, 5.8, 2, [
    "Round of 32: 5 different winners out of 16 matches",
    "Round of 16: 2 different winners out of 8",
    "Semi-Finals: 2 different — both strategies pick different Final 4",
    "Final: different champions (Heuristic: Spain, AI: France)",
], size=13, spacing=6)

# ========== SLIDE 9: Interactive Widgets ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.4, 11, 0.7, "Feature 5: Interactive Visualizations",
         size=32, bold=True, color=HEADING_COLOR)
blue_line(slide, 1.05)

add_text(slide, 0.8, 1.4, 5.5, 1.5,
    "All interactive features run inside the Jupyter notebook using ipywidgets. "
    "Users can explore predictions without writing any code — just select from "
    "dropdowns and click buttons.\n\n"
    "Three interactive components:",
    size=15, color=TEXT_COLOR)

widgets_info = [
    ("Group Explorer", "Select any group (A through L) and toggle between Heuristic and AI strategies. "
     "Shows a bar chart of standings (points + goal difference) and prints all match results for that group."),
    ("Head-to-Head Predictor", "Pick any 2 of the 48 teams from dropdown menus and click 'Predict Match'. "
     "Shows both heuristic and AI predictions side by side, with confidence and a strength comparison chart."),
    ("Bracket Round Viewer", "Select any round (Group Stage through Final) and toggle strategy. "
     "Shows a grouped bar chart of home vs away goals for each match, plus text results."),
]

for i, (title, desc) in enumerate(widgets_info):
    y = 3.2 + i * 1.3
    add_text(slide, 0.8, y, 2, 0.4, f"{i+1}. {title}", size=16, bold=True, color=BLUE)
    add_text(slide, 3.2, y, 4, 1, desc, size=12, color=TEXT_COLOR)

placeholder_box(slide, 7.5, 1.3, 5.3, 2.5, "INSERT SCREENSHOT:\nGroup Explorer widget\n(Cell 44)")
placeholder_box(slide, 7.5, 4.2, 5.3, 2.5, "INSERT SCREENSHOT:\nHead-to-Head widget\n(Cell 45)")

# ========== SLIDE 10: Explainability ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.5, 0.2, 12, 0.6, "Feature 6: Explainability — Why Does the Model Predict This?",
         size=30, bold=True, color=HEADING_COLOR, align=PP_ALIGN.CENTER)

add_img(slide, str(ASSETS / "fig_factor_breakdown.png"), 0.2, 1.0, width=6.3)

add_text(slide, 7, 1.0, 5.8, 3.5,
    "Every prediction is driven by three quantifiable factors:\n\n"
    "1. FIFA Seed Ranking (50% weight)\n"
    "   Lower seed = stronger team. Normalized to 0-1 scale.\n"
    "   This is the primary signal for the heuristic model.\n\n"
    "2. Historical World Cup Titles (30% weight)\n"
    "   Teams with more titles (Brazil: 5, Germany: 4, Italy: 4)\n"
    "   get a boost. Capped at 5 titles to avoid over-weighting.\n\n"
    "3. Pot Assignment (20% weight)\n"
    "   Pot 1 teams (hosts + top-ranked) score highest.\n"
    "   Reflects current FIFA confederation ranking.\n\n"
    "The stacked bar chart shows how these factors combine\n"
    "for the top 16 teams. Brazil and Argentina lead due to\n"
    "high seeds AND multiple World Cup titles.",
    size=13, color=TEXT_COLOR)

# ========== SLIDE 11: Evaluation ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 0.8, 0.4, 11, 0.7, "Evaluation and Honest Limitations",
         size=32, bold=True, color=HEADING_COLOR)
blue_line(slide, 1.05)

add_text(slide, 0.8, 1.4, 5.5, 0.5, "Accuracy Test: 2022 World Cup Results",
         size=20, bold=True, color=HEADING_COLOR)
add_text(slide, 0.8, 1.9, 5.5, 1.5,
    "We tested the heuristic predictor against 5 famous matches from the 2022 World Cup, "
    "deliberately choosing upsets to stress-test the model. The heuristic correctly predicted "
    "only 1 out of 5 (France vs Morocco). This is expected — seed-based prediction cannot "
    "capture underdog victories. The AI predictor does better by considering historical context, "
    "but football upsets remain fundamentally hard to predict.",
    size=14, color=TEXT_COLOR)

tests = [
    ("Match", "Predicted", "Actual", "Result"),
    ("Argentina vs Saudi Arabia", "Argentina", "Saudi Arabia", "Wrong"),
    ("Germany vs Japan", "Germany", "Japan", "Wrong"),
    ("France vs Morocco", "France", "France", "Correct"),
    ("Argentina vs France (Final)", "France", "Argentina", "Wrong"),
    ("Brazil vs Croatia", "Brazil", "Croatia", "Wrong"),
]
tbl = slide.shapes.add_table(len(tests), 4, Inches(0.8), Inches(3.6), Inches(5.5), Inches(2.5))
table = tbl.table
for ri, row in enumerate(tests):
    for ci, val in enumerate(row):
        cell = table.cell(ri, ci); cell.text = val
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(12); p.font.bold = ri == 0
            p.font.color.rgb = HEADING_COLOR if ri == 0 else TEXT_COLOR
            if ci == 3 and ri > 0:
                p.font.color.rgb = GREEN if val == "Correct" else RGBColor(0xDC, 0x26, 0x26)
        cell.fill.solid()
        cell.fill.fore_color.rgb = WHITE_BG if ri % 2 == 1 else LIGHT_BG

add_text(slide, 0.8, 6.3, 5, 0.5, "Accuracy: 1/5 (20%) — intentionally tested on upsets",
         size=14, bold=True, color=MUTED)

add_text(slide, 7, 1.4, 5.5, 0.5, "What Our System Cannot Do",
         size=20, bold=True, color=HEADING_COLOR)
add_bullets(slide, 7, 2.0, 5.5, 5, [
    "Historical data only goes through the 2022 World Cup and Euro 2024. "
    "Anything after that (transfers, injuries, coaching changes) is not captured.",
    "",
    "The model does not know about current player injuries, suspensions, "
    "or tactical formations. These are critical factors in real matches.",
    "",
    "Venue-specific conditions (altitude, climate, travel distance) are not "
    "modeled. Home advantage for USA/Canada/Mexico is only partially captured.",
    "",
    "The RAG system may over-represent teams with more historical data "
    "(European and South American teams have more World Cup matches).",
    "",
    "Football is inherently unpredictable. As the 2022 World Cup showed, "
    "upsets happen — and no model can fully account for that.",
], size=12, spacing=3)

# ========== SLIDE 12: Summary ==========
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_text(slide, 1, 0.5, 11, 0.8, "What We Built", size=40, bold=True,
         color=HEADING_COLOR, align=PP_ALIGN.CENTER)

features = [
    ("RAG-Powered Q&A",
     "Conversational agent answers any World Cup history question with evidence from 1,664 documents. "
     "Supports follow-up questions with memory."),
    ("Structured Predictions",
     "Match predictions with score, confidence, key factors, and stated limitations. "
     "Transparent reasoning, not black-box answers."),
    ("104-Match Bracket Simulator",
     "Complete tournament simulation with FIFA-rules standings, third-place solver, "
     "and pluggable prediction functions."),
    ("Multi-Strategy Comparison",
     "Same bracket run with heuristic and AI — side-by-side comparison of where "
     "simple rules and LLM reasoning agree and disagree."),
    ("Interactive Jupyter Widgets",
     "ipywidgets dropdowns for group explorer, head-to-head predictor, and bracket "
     "round viewer. No code needed to explore."),
    ("Explainability",
     "Factor breakdown charts showing exactly what drives each prediction: "
     "FIFA seed, World Cup titles, and pot assignment."),
]

for i, (title, desc) in enumerate(features):
    x = 0.8 + (i % 2) * 6.2
    y = 1.6 + (i // 2) * 1.85
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(5.8), Inches(1.6))
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT_BG
    shape.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB); shape.line.width = Pt(1)
    add_text(slide, x + 0.3, y + 0.15, 5.2, 0.4, title, size=18, bold=True, color=BLUE)
    add_text(slide, x + 0.3, y + 0.6, 5.2, 0.9, desc, size=12, color=TEXT_COLOR)

add_text(slide, 1, 7.0, 11, 0.4, "Thank you  —  Questions?",
         size=20, color=MUTED, align=PP_ALIGN.CENTER)

# ---- SAVE ----
prs.save(str(OUTPUT))
print(f"\nPresentation saved to: {OUTPUT}")
