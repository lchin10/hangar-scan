"""Web page for the judges: upload an object STL, run one mission, download the stitched .ply.

python app.py   ->   http://127.0.0.1:7860

The page has three steps (Upload, Scan, Results). Only the parts a step needs are visible.
"""
import json
import tempfile
from html import escape
from pathlib import Path

import gradio as gr

from run import ROOT, mm, run

EXAMPLE = ROOT / "example"   # a finished run of the sample 787: python run.py --out example
STEPS = ("Upload", "Scan", "Results")
UNIT_COLUMNS = ["Scanner or robot", "Before (deg)", "After (deg)", "Position (mm)", "Corrected"]
DETAILS = """Each scanner's position is first measured with a survey, which leaves a small angle error. The scanner then
lines up what it sees with the hangar map (a method called ICP) to correct that angle. A robot first follows its
wheels and gyro, which drift by a metre or more, then corrects its whole path the same way. The table compares
against the simulator's true position: angle error before and after the correction, and position error afterwards. For
robots it shows the worst moment of the drive. The true position is used only for this table, never for building the
point cloud."""

CSS = """
.gradio-container { max-width: 980px !important; width: 100% !important; margin: 0 auto !important; }
.status { height: 220px; }
.replay { display: block; width: 100%; height: clamp(380px, 60vh, 620px); border: 0; border-radius: 10px; }
.page-head { display: flex; justify-content: space-between; align-items: end; gap: 16px 32px; flex-wrap: wrap; padding: 20px 0 8px; }
.page-head h1 { margin: 0; font-size: 28px; line-height: 1.2; }
.page-head p { margin: 4px 0 0; color: var(--body-text-color-subdued); font-size: 16px; }
.steps { display: flex; gap: 20px; list-style: none; margin: 0; padding: 0; font-size: 15px; color: var(--body-text-color-subdued); }
.steps li { margin: 0; padding: 0 0 4px; border-bottom: 2px solid transparent; }
.steps li[aria-current] { color: var(--body-text-color); font-weight: 600; border-color: var(--body-text-color); }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; }
.tiles div { background: var(--background-fill-secondary); border-radius: 10px; padding: 14px 16px; }
.tiles dt, .tiles dd { margin: 0; }
.tiles dt, .tiles .note { font-size: 14px; color: var(--body-text-color-subdued); }
.tiles .value { font-size: 28px; font-weight: 600; line-height: 1.3; font-variant-numeric: tabular-nums; }
.empty { background: var(--background-fill-secondary); border-radius: 10px; padding: 20px; }
.empty h2 { margin: 0 0 4px; font-size: 20px; }
.empty p { margin: 0; }
footer { display: none !important; }
"""


def header(step):
    """Page title with the step list. step: 0 Upload, 1 Scan, 2 Results."""
    items = "".join(f"<li{' aria-current=step' if i == step else ''}>{'✓' if i < step else i + 1} {name}</li>"
                    for i, name in enumerate(STEPS))
    return (f"<div class='page-head'><div><h1>Hangar scan</h1><p>Lidar scanners on the walls, the crane and two robots find an unknown object in a hangar "
            f"and measure its surface.</p></div><ol class='steps'>{items}</ol></div>")


def tiles(summary):
    if not summary["object_found"]:
        return ("<div class='empty'><h2>No object found</h2><p>Everything the scanners saw belongs to the hangar. "
                "The object may be too small or too close to the floor. The point cloud is empty.</p></div>")
    score = summary["score"]
    cells = [("Surface covered", f"{score['coverage'][0.1] * 100:.1f}%",
              f"within 100 mm ({score['coverage'][0.003] * 100:.2f}% within 3 mm)"),
             ("Scan time", f"{summary['simulated_scan_time_s']:.0f} s", "simulated"),
             ("Typical error", mm(score["rms_mm"]), "RMS distance to the surface"),
             ("Collisions", f"{len(summary['collisions'])}", "with object, hangar or robots"),
             ("Points", f"{summary['output_points']:,}", "in one point cloud")]
    return "<dl class='tiles'>" + "".join(
        f"<div><dt>{name}</dt><dd class='value'>{value}</dd><dd class='note'>{note}</dd></div>"
        for name, value, note in cells) + "</dl>"


def replay_frame(path):
    """The replay page inside this page. The sandbox lets its script draw but not touch the rest of the page."""
    page = escape(Path(path).read_text(encoding="utf-8"))
    return f"<iframe class='replay' title='3D replay of the scan' sandbox='allow-scripts' srcdoc='{page}'></iframe>"


def results(summary, out):
    """What the Results step shows: the tiles, scan.ply, run_log.json, the scanner table and the 3D replay."""
    units = [[u["name"], f"{u['survey_angle_deg']:.3f}", f"{u['estimate_angle_deg']:.3f}", f"{u['estimate_pos_mm']:.1f}",
              "yes" if u["icp_accepted"] else "no, survey kept"] for u in summary["units"]]
    units += [[r["name"], f"{r['odometry_worst_deg']:.3f}", f"{r['estimate_worst_deg']:.3f}", f"{r['estimate_worst_mm']:.1f}",
               "yes" if r["icp_accepted"] else "no, wheels and gyro only"] for r in summary["robots"]]
    return tiles(summary), f"{out}/scan.ply", f"{out}/run_log.json", units, replay_frame(f"{out}/replay.html")


def saved_run():
    """The results of the finished example run, without scanning again."""
    summary = json.loads((EXAMPLE / "run_log.json").read_text(encoding="utf-8"))
    coverage = summary["score"]["coverage"]
    summary["score"]["coverage"] = {float(threshold): share for threshold, share in coverage.items()}   # JSON keys are text
    shown, *files = results(summary, EXAMPLE)
    return "<p>Saved run of the sample Boeing 787, made earlier with this same program.</p>" + shown, *files


def mission(stl_path, progress=gr.Progress()):
    """One full run, from the uploaded STL to the results."""
    if not stl_path:
        raise gr.Error("Choose an STL file first.", title="No file yet")
    out = tempfile.mkdtemp(prefix="hangar_scan_")   # one folder per run, so visitors never share files
    try:
        summary = run(stl_path, out, progress=lambda fraction, text: progress(fraction, desc=text))
    except ValueError as error:   # bad or misplaced STL: the message is written for the user
        raise gr.Error(str(error), title="This STL can't be scanned") from error
    return results(summary, out)


def show(step):
    """Header plus visibility of the three parts of the page."""
    return (header(step), *(gr.update(visible=i == step) for i in range(len(STEPS))))


theme = gr.themes.Base(primary_hue="neutral", neutral_hue="slate", font=["system-ui", "sans-serif"], text_size="lg").set(
    button_primary_background_fill="*neutral_900", button_primary_background_fill_hover="*neutral_700",
    button_primary_text_color="white", button_primary_background_fill_dark="*neutral_100",
    button_primary_background_fill_hover_dark="*neutral_300", button_primary_text_color_dark="*neutral_900")

with gr.Blocks(title="Hangar scan", theme=theme, css=CSS) as demo:
    head = gr.HTML(header(0), padding=False)
    with gr.Column() as upload_part:
        stl = gr.File(label="Object STL, in metres, placed in the hangar", file_types=[".stl"], type="filepath", height=200)
        with gr.Row():
            sample = gr.Button("Use the sample Boeing 787")
            start = gr.Button("Start scan", variant="primary")
        gr.HTML("<p>The scan takes one to two minutes and needs no settings.</p>", padding=False)
        example = gr.Button("See a finished Boeing 787 scan", visible=(EXAMPLE / "run_log.json").exists())
    with gr.Column(visible=False) as scan_part:
        status = gr.HTML("<div class='status'></div>")   # Gradio draws the progress bar over this area
    with gr.Column(visible=False) as result_part:
        replay = gr.HTML(padding=False)
        result = gr.HTML(padding=False)
        with gr.Row():
            cloud = gr.DownloadButton("Download point cloud (.ply)", variant="primary")
            again = gr.Button("Scan another object")
        with gr.Accordion("How each scanner and robot found its position", open=False):
            gr.Markdown(DETAILS)
            table = gr.Dataframe(headers=UNIT_COLUMNS, interactive=False, show_label=False,
                                 column_widths=["28%", "18%", "18%", "20%", "16%"])
            log = gr.DownloadButton("Download run log (.json)", size="md")

    parts = [head, upload_part, scan_part, result_part]
    sample.click(lambda: str(ROOT / "data" / "b787_10.stl"), None, stl, api_name=False)
    # One mission at a time: each needs most of the CPU and about 1.5 GB of memory.
    scan = start.click(lambda: show(1), None, parts, api_name=False, show_progress="hidden").then(
        mission, stl, [result, cloud, log, table, replay], concurrency_limit=1, show_progress_on=status, api_name="mission")
    scan.success(lambda: show(2), None, parts, api_name=False, show_progress="hidden")
    scan.failure(lambda: show(0), None, parts, api_name=False, show_progress="hidden")
    example.click(saved_run, None, [result, cloud, log, table, replay], api_name="example").success(
        lambda: show(2), None, parts, api_name=False, show_progress="hidden")
    again.click(lambda: (*show(0), None), None, [*parts, stl], api_name=False, show_progress="hidden")

demo.queue(max_size=10)

if __name__ == "__main__":
    demo.launch(max_file_size="200mb", ssr_mode=False)   # no Node.js server-side rendering: same page everywhere
