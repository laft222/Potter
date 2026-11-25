"""Static figures and real-time animation for the motion comparison."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw

from ..data import atomic_bytes
from ..export import path_data, svg_root, write_png, xml
from ..geometry import arc_samples
from ..phase13.render import INK_WIDTH
from ..stroke_visuals import typography

PAPER = "#fcfbf7"
INK = (33, 43, 55)
PAGE = "#eaf0f2"
TITLE = "#183444"
SECONDARY = "#526a78"
SPEED_COLORS = matplotlib.colormaps["viridis"]
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if FONT.is_file():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()


def tone(dose):
    weight = np.clip(.52 + dose*.63, .45, 1.)
    return tuple(round(252 - (252-c)*weight) for c in INK)


def quad(a, b, wa, wb):
    tangent = b-a
    norm = np.linalg.norm(tangent)
    if norm <= 1e-10:
        return None
    normal = .5*np.array([-tangent[1], tangent[0]])/norm
    return np.array([a+normal*wa, b+normal*wb, b-normal*wb, a-normal*wa])


def stipple(draw, a, b, wa, wb, color):
    polygon = quad(a, b, wa, wb)
    if polygon is not None:
        draw.polygon(list(map(tuple, polygon)), fill=color)
    for vec, width in ((a, wa), (b, wb)):
        if width > 0:
            x, y = vec
            rad = width*.5
            draw.ellipse((x-rad, y-rad, x+rad, y+rad), fill=color)


def drawable(phase):
    # Geometric exports place ink on the modeled Bézier stroke; lift/contact
    # faults outside those strokes are reported separately in the timeline.
    return phase.kind == "stroke"


def paint(scene, records, phases, mode, scale=13., speed=False):
    width, height = scene["size_mm"]
    canvas = Image.new("RGB", (max(1, round(width*scale*2)), max(1, round(height*scale*2))), PAPER)
    draw = ImageDraw.Draw(canvas)
    if mode in {"phase13", "speed"} and not speed:
        for item in records:
            coordinates = arc_samples(item["curve"], 150)*scale*2
            sw = INK_WIDTH*scene["em_mm"]/109 * scale*2
            draw.line(list(map(tuple, coordinates)), fill=INK, width=max(1, round(sw)), joint="curve")
            for p in coordinates[[0, -1]]:
                r = sw*.5
                draw.ellipse((p[0]-r, p[1]-r, p[0]+r, p[1]+r), fill=INK)
    else:
        for phase in phases:
            if not drawable(phase):
                continue
            xy = phase.xy*scale*2
            for i in range(len(xy)-1):
                widths = phase.width[i:i+2]*scale*2
                if widths.max() <= 0:
                    continue
                if speed:
                    color = tuple(round(255*c) for c in SPEED_COLORS(
                        min(1., phase.xy_speed[i:i+2].mean()/65.))[:3])
                    widths = np.maximum(widths, 1.15*scale/5)
                else:
                    color = INK if mode=="speed" else tone(float(phase.ink[i:i+2].mean()))
                stipple(draw, xy[i], xy[i+1], *widths, color)
    return canvas.resize((max(1, round(width*scale)), max(1, round(height*scale))), Image.Resampling.LANCZOS)


def export_svg(path, scene, records, phases, mode):
    width, height = scene["size_mm"]
    root = svg_root(width, height)
    root.set("width", f"{width:.5f}mm")
    root.set("height", f"{height:.5f}mm")
    for index, item in enumerate(records):
        center = xml("path", d=path_data(item["curve"]), fill="none", stroke="#212b37",
                     **{"stroke-linecap": "round", "stroke-linejoin": "round", "data-role": "centerline",
                        "data-stroke": str(index), "stroke-width": str(INK_WIDTH*scene["em_mm"]/109)})
        if mode not in {"phase13", "speed"}:
            center.set("visibility", "hidden")
        root.append(center)
    for phase in phases:
        if mode == "speed":
            break
        if not drawable(phase):
            continue
        group = xml("g", **{"data-role": "ink", "data-stroke": str(phase.stroke_index)})
        for i, (a, b) in enumerate(zip(phase.xy[:-1], phase.xy[1:])):
            wa, wb = phase.width[i:i+2]
            if max(wa, wb) <= 0:
                continue
            color = INK if mode=="speed" else tone(float(phase.ink[i:i+2].mean()))
            color = "#%02x%02x%02x" % color
            outline = quad(a, b, wa, wb)
            if outline is not None:
                group.append(xml("polygon", points=" ".join(f"{x:.5f},{y:.5f}" for x, y in outline), fill=color))
            group.append(xml("circle", cx=f"{b[0]:.5f}", cy=f"{b[1]:.5f}", r=f"{.5*wb:.5f}", fill=color))
            if i == 0:
                group.append(xml("circle", cx=f"{a[0]:.5f}", cy=f"{a[1]:.5f}", r=f"{.5*wa:.5f}", fill=color))
        root.append(group)
    atomic_bytes(path, ET.tostring(root, encoding="utf-8", xml_declaration=True))


def title(draw, name, subtitle):
    draw.text((22, 12), name, fill=TITLE, font=typography(27, True))
    draw.text((24, 52), subtitle, fill=SECONDARY, font=typography(14))


def trimmed(image):
    backdrop = np.asarray(Image.new("RGB", (1, 1), PAPER))[0, 0]
    ys, xs = np.where(np.linalg.norm(np.asarray(image).astype(float)-backdrop, axis=2) > 12)
    if len(xs):
        return image.crop((max(0, xs.min()-12), max(0, ys.min()-12),
                           min(image.width, xs.max()+13), min(image.height, ys.max()+13)))
    return image


def comparison_sheet(path, image_rows, title_text, subtitle):
    """Lay out equal-scale rendered panels without independently resizing each method."""
    max_width = max(image.width for _, image in image_rows)
    gain = min(1., 1140/max_width)
    panels = [(label, image.resize((round(image.width*gain), round(image.height*gain)), Image.Resampling.LANCZOS))
              if gain<1 else (label, image) for label, image in image_rows]
    max_width = max(i.width for _, i in panels)
    canvas = Image.new("RGB", (max(760, max_width+221), 88+sum(i.height+14 for _, i in panels)), PAGE)
    draw = ImageDraw.Draw(canvas)
    title(draw, title_text, subtitle)
    y = 85
    for label, image in panels:
        draw.text((24, y+11), label, fill=TITLE, font=typography(16, True))
        canvas.paste(image, (192, y))
        y += image.height + 14
    write_png(path, canvas, {})


def speed_map(path, scene, records, phases, mode):
    content = paint(scene, records, phases, mode, scale=17, speed=True)
    width = max(690, content.width+40)
    canvas = Image.new("RGB", (width, content.height+166), PAGE)
    draw = ImageDraw.Draw(canvas)
    title(draw, "筆記速度の分布", "色は用紙上のペン速度。線がない移動区間は図から省略。")
    canvas.paste(content, (20, 77))
    y = content.height+92
    for i in range(386):
        color = tuple(round(255*c) for c in SPEED_COLORS(i/385)[:3])
        draw.line((25+i, y, 25+i, y+15), fill=color)
    for x in (0, 10, 20, 30, 40, 50, 65):
        draw.text((20+round(x*385/65), y+20), str(x), fill=TITLE, font=typography(12))
    draw.text((431, y+5), "mm/s", fill=TITLE, font=typography(13))
    write_png(path, canvas, {"mode": mode})


def atlas(path, items, em):
    columns, width, height = 9, 178, 113
    rows = (len(items)+columns-1)//columns
    canvas = Image.new("RGB", (36+columns*width, 86+rows*height), PAGE)
    draw = ImageDraw.Draw(canvas)
    title(draw, f"全仮名 {len(items)} 字の肉付け前後", f"補正済み軌跡は同一。左は固定幅、右は荷重と速度に応じた可変幅。文字枠 {em:g} mm。")
    for i, (char, before, after) in enumerate(items):
        x, y = 19+(i%columns)*width, 84+(i//columns)*height
        for offset, image in [(0, before), (81, after)]:
            panel = image.copy()
            panel.thumbnail((78, 82), Image.Resampling.LANCZOS)
            canvas.paste(panel, (x+offset+(78-panel.width)//2, y+(82-panel.height)//2))
        draw.text((x, y+80), char, fill=TITLE, font=typography(15, True))
        draw.text((x+23, y+85), f"U+{ord(char):04X}", fill=SECONDARY, font=typography(11))
    write_png(path, canvas, {"characters": len(items)})


def profiles_plot(path, records, ideal, machine):
    direct = {p.stroke_index: p for p in ideal if p.kind=="stroke"}
    constrained = {p.stroke_index: p for p in machine if p.kind=="stroke"}
    selected = []
    for kind in ("stop", "hook", "sweep", "dot"):
        possible = [i for i, p in direct.items() if p.info["ending"]==kind]
        if possible:
            selected.append(max(possible, key=lambda idx: direct[idx].s[-1]))
    fig, axes = plt.subplots(len(selected), 3, figsize=(13, 2.35*len(selected)), squeeze=False,
                             constrained_layout=True)
    for j, text in enumerate(("XY速度 (mm/s)", "XY加速度 (mm/s²)", "ペン荷重 (N)")):
        axes[0, j].set_title(text)
    labels = {"stop": "止め", "sweep": "払い", "hook": "はね", "dot": "点"}
    for row, index in enumerate(selected):
        item = records[index]
        for p, col, style, label in ((direct[index], "#027d85", "-", "理想運筆"),
                                     (constrained[index], "#aa571f", "--", "A1 mini 制約")):
            t = (p.time-p.time[0])*1000.
            for column, data in enumerate((p.xy_speed, p.xy_acceleration, p.force)):
                ax = axes[row, column]
                ax.plot(t, data, style, color=col, linewidth=1.75, label=label)
        for ax in axes[row]:
            ax.grid(alpha=.22)
            ax.set_ylim(bottom=0)
            ax.set_xlim(left=0)
        axes[row, 0].set_ylabel(f"{item['character']} {item['stroke_order']}画\n{labels[direct[index].info['ending']]}")
    for ax in axes[-1]:
        ax.set_xlabel("筆画開始からの時間 (ms)")
    axes[0, -1].legend(loc="upper right", fontsize=9)
    fig.suptitle("止め、はね、払い、点の運筆プロファイル", fontsize=19)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def z_plot(path, records, phases):
    chosen = max((p for p in phases if p.kind=="stroke" and p.info["ending"]=="sweep"),
                 key=lambda p:p.s[-1], default=None)
    if chosen is None:
        chosen = next(p for p in phases if p.kind=="stroke")
    index = chosen.stroke_index
    relevant = [p for p in phases if p.stroke_index==index and p.kind!="travel"]
    item = records[index]
    start = relevant[0].time[0]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for i, p in enumerate(relevant):
        t = (p.time-start)*1000
        if p.kind == "stroke":
            for ax in axes:
                ax.axvspan(t[0], t[-1], alpha=.11, color="#027d85")
        axes[0].plot(t, p.xy_speed, color="#027d85", label="XY速度" if i==0 else None)
        axes[1].plot(t, p.z, color="#027d85", label="Z指令" if i==0 else None)
        axes[1].plot(t, p.actual_z, "--", color="#aa571f", label="ホルダー応答" if i==0 else None)
        axes[2].plot(t, p.force, color="#aa571f", label="推定荷重" if i==0 else None)
        if p.target_force is not None:
            axes[2].plot(t, p.target_force, ":", color="#027d85", label="目標荷重")
    axes[0].set_ylabel("速度 (mm/s)")
    axes[1].set_ylabel("高さ (mm)")
    axes[2].set_ylabel("荷重 (N)")
    axes[2].set_xlabel("接近開始からの時間 (ms)")
    for a in axes:
        a.legend(loc="best", fontsize=9)
        a.grid(alpha=.22)
    fig.suptitle(f"A1 mini の XY・Z 同期  「{item['character']}」第{item['stroke_order']}画", fontsize=18)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def realtime(path, scene, phases, mode, fps):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Install ffmpeg to export real-time MP4")
    width_mm, height_mm = scene["size_mm"]
    scale = min(20., 1100./width_mm, 560./height_mm)
    width = max(640, 2*((round(width_mm*scale)+25)//2))
    height = 2*((round(height_mm*scale)+64)//2)
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    offset = np.array([10., 49.])
    path.parent.mkdir(parents=True, exist_ok=True)
    end = float(phases[-1].time[-1])
    hold = .45
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".mp4")
    os.close(descriptor)
    runner = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format",
              "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
              "-an", "-threads", "2", "-c:v", "libx264", "-preset", "veryfast",
              "-pix_fmt", "yuv420p", "-movflags", "+faststart", name]
    process = subprocess.Popen(runner, stdin=subprocess.PIPE)
    phase_index, sample_index = 0, 0
    try:
        with process.stdin as pipe:
            for frame in range(int(np.ceil((end+hold)*fps))):
                t = min(end, frame/fps)
                while phase_index < len(phases):
                    p = phases[phase_index]
                    while sample_index+1 < len(p.time) and p.time[sample_index+1] <= t:
                        if p.kind=="stroke":
                            a, b = p.xy[sample_index:sample_index+2]*scale+offset
                            width_a, width_b = p.width[sample_index:sample_index+2]*scale
                            stipple(draw, a, b, width_a, width_b, tone(float(p.ink[sample_index+1])))
                        sample_index += 1
                    if sample_index+1 < len(p.time):
                        break
                    phase_index += 1
                    sample_index = 0
                image = canvas.copy()
                overlay = ImageDraw.Draw(image)
                mode_label = "A1 mini 制約" if mode=="a1" else "理想運筆"
                overlay.rectangle((0, 0, width, 43), fill=PAGE)
                overlay.text((12, 8), f"{mode_label}  /  {t:05.2f} s  •  1×", fill=TITLE, font=typography(14, True))
                if phase_index < len(phases):
                    p = phases[phase_index]
                    at, after = p.time[sample_index:sample_index+2]
                    f = np.clip((t-at)/(after-at), 0., 1.)
                    if p.kind=="stroke":
                        v0, v1 = p.xy_speed[sample_index:sample_index+2]
                        f = f*(2*v0+(v1-v0)*f)/max(v0+v1, 1e-9)
                    points = p.xy[sample_index:sample_index+2]*scale + offset
                    pos = (1-f)*points[0]+f*points[1]
                    if p.kind=="stroke":
                        widths = p.width[sample_index:sample_index+2]*scale
                        stipple(overlay, points[0], pos, widths[0], (1-f)*widths[0]+f*widths[1],
                                tone(float(p.ink[sample_index])))
                    x, y = pos
                    overlay.ellipse((x-2.5, y-2.5, x+2.5, y+2.5),
                                    outline="#ae5a27" if p.contact[sample_index] else "#53809c", width=1)
                pipe.write(image.tobytes())
        if process.wait() != 0:
            raise ValueError("ffmpeg did not finish the writing animation")
        os.replace(name, path)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        Path(name).unlink(missing_ok=True)
    return {"writing_seconds": end, "fps": fps, "final_hold_seconds": hold}
