import json
import re
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
TEX_FILES = [
    (HERE.parent / "main.tex", 16.51),
    (HERE.parent.parent / "si" / "SI.tex", 16.4),
]
ALLOWED_FONTS = {
    "Arial", "ArialMT", "Arial-BoldMT", "Arial-ItalicMT",
    "Arial-BoldItalicMT", "ArialNarrow", "Helvetica", "Helvetica-Bold",
    "Helvetica-Oblique", "Helvetica-BoldOblique",
}
INCLUDEGRAPHICS = re.compile(
    r"\\includegraphics\s*\[(?P<opts>[^\]]*)\]\s*\{(?P<path>[^}]+)\}"
)


def requested_width_cm(opts, textwidth_cm):
    match = re.search(r"width\s*=\s*([0-9.]+)\s*cm", opts)
    if match:
        return float(match.group(1))
    match = re.search(r"width\s*=\s*([0-9.]+)\s*\\textwidth", opts)
    if match:
        return float(match.group(1)) * textwidth_cm
    if r"\textwidth" in opts or r"\columnwidth" in opts:
        return textwidth_cm
    return textwidth_cm


def figure_report(pdf_path, requested_cm, textwidth_cm):
    doc = fitz.open(pdf_path)
    page = doc[0]
    width_cm = page.rect.width / 72.0 * 2.54
    height_cm = page.rect.height / 72.0 * 2.54
    spans = []
    boxes = []
    fonts = set()
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = span["text"].strip()
                if not text:
                    continue
                spans.append((float(span["size"]), span["font"], text[:60]))
                fonts.add(span["font"])
                boxes.append((fitz.Rect(span["bbox"]), text[:20]))
    overlaps = []
    for i in range(len(boxes)):
        rect_i, text_i = boxes[i]
        for j in range(i + 1, len(boxes)):
            rect_j, text_j = boxes[j]
            inter = rect_i & rect_j
            if inter.is_empty or inter.width <= 0 or inter.height <= 0:
                continue
            small = min(rect_i.get_area(), rect_j.get_area())
            if small <= 0:
                continue
            ratio = inter.get_area() / small
            if ratio >= 0.20:
                overlaps.append({
                    "text_a": text_i,
                    "text_b": text_j,
                    "overlap_fraction": round(ratio, 2),
                })
    page_rect = page.rect
    outside = []
    for rect, text in boxes:
        if (rect.x0 < page_rect.x0 - 0.5 or rect.y0 < page_rect.y0 - 0.5
                or rect.x1 > page_rect.x1 + 0.5
                or rect.y1 > page_rect.y1 + 0.5):
            outside.append(text)
    min_span = min(spans, key=lambda s: s[0]) if spans else (0.0, "", "")
    scale = requested_cm / width_cm if width_cm else 0.0
    effective_size = min_span[0] * scale
    raster = []
    for image in page.get_images(full=True):
        xref = image[0]
        pix_w, pix_h = image[2], image[3]
        bbox = page.get_image_bbox(image)
        dpi_x = pix_w / (bbox.width / 72.0)
        dpi_y = pix_h / (bbox.height / 72.0)
        raster.append({
            "pixels": [pix_w, pix_h],
            "placed_cm": [round(bbox.width / 72 * 2.54, 2),
                          round(bbox.height / 72 * 2.54, 2)],
            "dpi": [round(dpi_x), round(dpi_y)],
        })
    doc.close()
    min_raster_dpi = min(
        (min(r["dpi"]) for r in raster if r.get("dpi")), default=None)
    bad_fonts = sorted(f for f in fonts if f not in ALLOWED_FONTS)
    is_toc = "TOC" in pdf_path.name.upper()
    checks = {
        "width_ok": abs(width_cm - (8.25 if is_toc else
                                    (17.78 if requested_cm > 15 else 8.25))) <= 0.03,
        "font_family_ok": not bad_fonts,
        "text_vector_ok": bool(spans),
        "min_size_at_print_ok": effective_size >= 8.0,
        "raster_dpi_ok": (min_raster_dpi is None or min_raster_dpi >= 300),
        "no_text_overlap": not overlaps,
        "no_text_outside_page": not outside,
    }
    if is_toc:
        checks["toc_height_ok"] = abs(height_cm - 4.45) <= 0.03
    report = {
        "file": pdf_path.name,
        "page_cm": [round(width_cm, 3), round(height_cm, 3)],
        "requested_print_width_cm": round(requested_cm, 2),
        "scale": round(scale, 4),
        "text_spans": len(spans),
        "min_font_size_src_pt": round(min_span[0], 2),
        "smallest_span": {"text": min_span[2], "font": min_span[1]},
        "min_font_size_print_pt": round(effective_size, 2),
        "fonts": sorted(fonts),
        "disallowed_fonts": bad_fonts,
        "raster_images": raster,
        "min_raster_dpi": min_raster_dpi,
        "text_overlaps": overlaps,
        "text_outside_page": outside,
        "checks": checks,
        "pass": all(checks.values()),
    }
    return report


def main():
    reports = []
    for tex_path, textwidth_cm in TEX_FILES:
        base = tex_path.parent
        text = tex_path.read_text(encoding="utf-8")
        for match in INCLUDEGRAPHICS.finditer(text):
            opts = match.group("opts")
            rel = match.group("path").strip()
            target = Path(rel) if Path(rel).is_absolute() else base / rel
            if not target.exists():
                target = Path(str(target) + ".pdf")
            requested = requested_width_cm(opts, textwidth_cm)
            report = figure_report(target, requested, textwidth_cm)
            report["tex"] = tex_path.name
            report["path"] = rel
            reports.append(report)

    json_path = HERE / "self_check_report.json"
    txt_path = HERE / "self_check_report.txt"
    json_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    lines = []
    header = ("file | page_cm | print_width_cm | scale | min_src_pt | "
              "min_print_pt | fonts | raster | overlaps | outside | result")
    lines.append(header)
    for r in reports:
        lines.append(
            f"{r['file']} | {r['page_cm'][0]:.2f}x{r['page_cm'][1]:.2f} | "
            f"{r['requested_print_width_cm']:.2f} | {r['scale']:.4f} | "
            f"{r['min_font_size_src_pt']:.2f} | "
            f"{r['min_font_size_print_pt']:.2f} | "
            f"{','.join(r['fonts'])} | "
            f"{len(r['raster_images'])} | {len(r['text_overlaps'])} | "
            f"{len(r['text_outside_page'])} | "
            f"{'PASS' if r['pass'] else 'FAIL'}")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in reports:
        print(("PASS" if r["pass"] else "FAIL"), r["file"],
              r["page_cm"], r["min_font_size_src_pt"],
              r["min_font_size_print_pt"], r["fonts"],
              "overlaps", len(r["text_overlaps"]),
              "outside", len(r["text_outside_page"]))


if __name__ == "__main__":
    main()
