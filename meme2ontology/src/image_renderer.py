from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .models import ROOT


def font(size):
    for name in ['/System/Library/Fonts/Supplemental/Arial Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']:
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def render(template, captions, uploaded=None):
    path = ROOT / template['image_path']
    if uploaded is not None:
        image = ImageOps.exif_transpose(Image.open(BytesIO(uploaded))).convert('RGB')
    elif path.is_file():
        image = Image.open(path).convert('RGB')
    else:
        image = Image.new('RGB', (1000, 700), '#24304b')
        ImageDraw.Draw(image).text((40, 30), template['name'] + ' (upload template)', font=font(30), fill='white')
    image.thumbnail((1400, 1400))
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for role, box in template['caption_boxes'].items():
        text = captions.get(role, '').strip()[:220]
        if not text:
            continue
        x, y, bw, bh = box
        x, y, bw, bh = int(x*w), int(y*h), int(bw*w), int(bh*h)
        lines = []
        for size in range(max(14, int(w*.042)), 10, -1):
            f = font(size)
            lines, line = [], ''
            # Wrap even long unbroken labels.
            for word in text.split():
                fragments = [word[i:i+25] for i in range(0, len(word), 25)]
                for fragment in fragments:
                    trial = (line + ' ' + fragment).strip()
                    if draw.textlength(trial, font=f) > bw - 12 and line:
                        lines.append(line)
                        line = fragment
                    else:
                        line = trial
            if line:
                lines.append(line)
            if len(lines)*(size+5) < bh-10 and all(draw.textlength(v, font=f) < bw-8 for v in lines):
                break
        overlay = Image.new('RGBA', image.size)
        ImageDraw.Draw(overlay).rounded_rectangle((x,y,x+bw,y+bh), radius=6, fill=(0,0,0,155))
        image = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
        draw = ImageDraw.Draw(image)
        top = y + max(4, (bh-len(lines)*(size+5))//2)
        for line in lines:
            draw.text((x+bw/2, top), line, anchor='mt', font=f, fill='white', stroke_width=1, stroke_fill='black')
            top += size+5
    out = BytesIO()
    image.save(out, format='PNG')
    return out.getvalue()


def captions_for(event, result):
    def short(label):
        label=' '.join(label.split())
        if len(label)<=80:return label
        shortened=label[:77].rsplit(' ',1)[0]
        return (shortened or label[:77])+'…'
    labels = {e.id:short(e.label) for e in event.entities}
    # Labels only: no new allegations or LLM necessary for today's demo.
    return {role: labels.get(entity, '') for role, entity in result['mapping'].items()}
