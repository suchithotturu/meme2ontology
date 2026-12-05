"""Stage 3: Deterministic word-wrapping and font-downscaling PNG meme renderer."""
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .models import ROOT, TemplateCandidate, TemplateDefinition
from .text_utils import enforce_six_word_label


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _line_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> float:
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=1)
    return float(bbox[2] - bbox[0])


def _line_height(draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont, size: int) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font, stroke_width=1)
    return max(size, int(bbox[3] - bbox[1]))


def _wrap_for_font(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> List[str]:
    lines: List[str] = []
    current = ""
    for word in text.split():
        # If a single word alone exceeds max_width, split it deterministically by characters.
        chunks: List[str] = []
        if _line_width(draw, word, font) <= max_width:
            chunks = [word]
        else:
            buf = ""
            for ch in word:
                if buf and _line_width(draw, buf + ch, font) > max_width:
                    chunks.append(buf)
                    buf = ch
                else:
                    buf += ch
            if buf:
                chunks.append(buf)
        for chunk in chunks:
            trial = f"{current} {chunk}".strip()
            if current and _line_width(draw, trial, font) > max_width:
                lines.append(current)
                current = chunk
            else:
                current = trial
    if current:
        lines.append(current)
    return lines


def layout_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    box_w: int,
    box_h: int,
    max_font_size: Optional[int] = None,
    min_font_size: int = 8,
) -> Tuple[ImageFont.ImageFont, List[str], int, int]:
    """Deterministically wrap and downscale text so it never overflows (box_w, box_h)."""
    pad_x = min(12, max(4, box_w // 12))
    pad_y = min(10, max(4, box_h // 10))
    usable_w = max(16, box_w - pad_x)
    usable_h = max(12, box_h - pad_y)
    start = max_font_size if max_font_size is not None else max(14, min(42, int(box_h * 0.42)))

    chosen_font = load_font(min_font_size)
    chosen_lines = _wrap_for_font(draw, text, chosen_font, usable_w)
    chosen_step = _line_height(draw, chosen_font, min_font_size) + 2
    chosen_size = min_font_size

    for size in range(max(start, min_font_size), min_font_size - 1, -1):
        font = load_font(size)
        lines = _wrap_for_font(draw, text, font, usable_w)
        lh = _line_height(draw, font, size)
        gap = max(2, int(size * 0.16))
        step = lh + gap
        total_h = len(lines) * lh + max(0, len(lines) - 1) * gap
        widest = max((_line_width(draw, line, font) for line in lines), default=0.0)
        if total_h <= usable_h and widest <= usable_w:
            return font, lines, step, size
        chosen_font, chosen_lines, chosen_step, chosen_size = font, lines, step, size

    return chosen_font, chosen_lines, chosen_step, chosen_size


def _template_dict(template: Union[TemplateDefinition, dict]) -> dict:
    return template.model_dump() if isinstance(template, TemplateDefinition) else dict(template)


def captions_for(candidate: TemplateCandidate, template: Union[TemplateDefinition, dict]) -> Dict[str, str]:
    """Map template slot names -> crisp <=6-word display_labels via slot_mapping."""
    tpl = _template_dict(template)
    slot_mapping = tpl.get("slot_mapping") or {role: role for role in tpl.get("roles", {})}
    result: Dict[str, str] = {}
    for slot, role in slot_mapping.items():
        entity = candidate.role_bindings.get(role)
        result[slot] = enforce_six_word_label(entity.display_label) if entity else ""
    return result


def measure_layout(template: Union[TemplateDefinition, dict], captions: Dict[str, str]) -> Dict[str, dict]:
    """Measure exact pixel geometry for every caption slot on the target template image."""
    tpl = _template_dict(template)
    path = ROOT / tpl.get("image_path", "")
    if path.is_file():
        image = Image.open(path).convert("RGB")
    else:
        image = Image.new("RGB", (1000, 700), "#24304b")
    image.thumbnail((1400, 1400))
    draw = ImageDraw.Draw(image)
    w, h = image.size
    measurements: Dict[str, dict] = {}
    for slot, box in tpl.get("caption_boxes", {}).items():
        text = " ".join((captions.get(slot) or "").split())
        if not text:
            continue
        x, y, bw, bh = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
        font, lines, step, size = layout_text(draw, text, bw, bh, max_font_size=max(14, int(w * 0.042)))
        lh = _line_height(draw, font, size)
        gap = max(2, step - lh)
        total_h = len(lines) * lh + max(0, len(lines) - 1) * gap
        max_w = max((_line_width(draw, line, font) for line in lines), default=0.0)
        measurements[slot] = {
            "box_w": bw,
            "box_h": bh,
            "max_line_w": max_w,
            "total_h": total_h,
            "font_size": size,
            "lines": lines,
        }
    return measurements


def render(
    template: Union[TemplateDefinition, dict],
    captions: Dict[str, str],
    uploaded: Optional[bytes] = None,
) -> bytes:
    """Render meme template PNG with deterministic non-overflow slot captions."""
    tpl = _template_dict(template)
    path = ROOT / tpl.get("image_path", "")
    if uploaded is not None:
        image = ImageOps.exif_transpose(Image.open(BytesIO(uploaded))).convert("RGB")
    elif path.is_file():
        image = Image.open(path).convert("RGB")
    else:
        image = Image.new("RGB", (1000, 700), "#24304b")
        ImageDraw.Draw(image).text((40, 30), tpl.get("name", "Template") + " (upload image)", font=load_font(30), fill="white")

    image.thumbnail((1400, 1400))
    draw = ImageDraw.Draw(image)
    w, h = image.size

    for slot, box in tpl.get("caption_boxes", {}).items():
        text = " ".join((captions.get(slot) or "").split())
        if not text:
            continue
        x, y, bw, bh = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
        font, lines, step, size = layout_text(draw, text, bw, bh, max_font_size=max(14, int(w * 0.042)))
        lh = _line_height(draw, font, size)
        gap = max(2, step - lh)
        total_h = len(lines) * lh + max(0, len(lines) - 1) * gap

        overlay = Image.new("RGBA", image.size)
        ImageDraw.Draw(overlay).rounded_rectangle((x, y, x + bw, y + bh), radius=6, fill=(0, 0, 0, 165))
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(image)

        top = y + max(2, (bh - total_h) // 2)
        for line in lines:
            draw.text((x + bw / 2, top), line, anchor="mt", font=font, fill="white", stroke_width=1, stroke_fill="black")
            top += step

    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()
