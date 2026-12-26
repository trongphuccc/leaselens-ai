"""Draws the two synthetic contracts in docs/samples/.

    python scripts/generate_sample_contracts.py

Every name, number and address is invented. The PDF has selectable text and the photo does not, so
together they cover both ways a file can enter the pipeline.
"""

import random
from pathlib import Path

import matplotlib
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "samples"
PDF_NAME, PHOTO_NAME = "sample_risky_lease.pdf", "sample_lease_photo.png"

# matplotlib ships DejaVu, which covers Vietnamese on every platform.
_FALLBACK_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_FONTS = {
    False: ["times.ttf", "Times New Roman.ttf", str(_FALLBACK_DIR / "DejaVuSerif.ttf")],
    True: ["timesbd.ttf", "Times New Roman Bold.ttf", str(_FALLBACK_DIR / "DejaVuSerif-Bold.ttf")],
}

PDF_TITLE = "HỢP ĐỒNG THUÊ PHÒNG TRỌ"
PDF_PARTIES = [
    "<b>BÊN A (Bên cho thuê):</b> Ông Nguyễn Minh Quân",
    "CCCD số: 079098001234. Điện thoại: 0900 112 233",
    "Số tài khoản nhận tiền: 0123456789, Ngân hàng Minh Họa",
    "<b>BÊN B (Bên thuê):</b> Bà Trần Thu Hà",
    "CCCD số: 079203005678. Điện thoại: 0900 445 566",
]
PDF_CLAUSES = [
    ("Phòng cho thuê", "Phòng số 05, diện tích 20 m², tại nhà số 00 đường Ví Dụ, có gác lửng, một "
     "máy lạnh và một tủ quần áo. Số người ở tối đa là 02 người."),
    ("Thời hạn và giá thuê", "Hợp đồng kéo dài 12 tháng, từ 01/01/2027 đến hết 31/12/2027. Giá "
     "thuê 3.800.000 đồng/tháng, trả trong 05 ngày đầu mỗi tháng và giữ nguyên suốt thời hạn thuê."),
    ("Tiền đặt cọc", "Bên B đặt cọc 7.600.000 đồng khi ký hợp đồng. Bên B dọn đi vào bất cứ lúc "
     "nào, kể cả khi đã ở hết hạn hoặc do lỗi của Bên A, đều không được nhận lại tiền cọc."),
    ("Điện, nước", "Tiền điện tính 4.500 đồng/kWh theo công tơ phụ, không phụ thuộc hóa đơn của "
     "công ty điện lực. Tiền nước theo hóa đơn của đơn vị cấp nước."),
    ("Lấy lại phòng", "Khi cần dùng phòng vào việc riêng, Bên A chỉ phải nhắn tin trước 48 giờ. "
     "Hết 48 giờ, Bên B phải dọn đi và không được đòi bồi thường."),
    ("Đăng ký tạm trú", "Bên A đưa giấy tờ nhà cho Bên B làm thủ tục tạm trú ngay trong tuần "
     "nhận phòng."),
]  # fmt: skip

PHOTO_TITLE = "GIẤY CHO THUÊ PHÒNG"
PHOTO_LINES = [
    "Bên A (Bên cho thuê): Bà Lê Ngọc Mai",
    "CCCD: 079185004321 - ĐT: 0900 778 899",
    "Bên B (Bên thuê): Anh Phạm Gia Huy",
    "CCCD: 079204008765 - ĐT: 0900 223 344",
    "Điều 1. Phòng số 3 rộng 16 m², ở từ 15/01/2027 trong 06 tháng, giá 2.600.000 đồng/tháng, "
    "đặt cọc 2.600.000 đồng.",
    "Điều 2. Trong thời gian thuê, Bên A được tăng giá phòng vào bất kỳ tháng nào mà không cần "
    "hỏi ý kiến hay báo trước cho Bên B.",
    "Điều 3. Chìa khóa dự phòng do Bên A giữ. Bên A được mở cửa vào phòng kiểm tra mọi lúc, kể "
    "cả khi Bên B đi vắng và chưa đồng ý.",
    "Điều 4. Bên B không được khai báo hay làm thủ tục đăng ký tạm trú ở đây. Nếu tự ý "
    "làm thì phải nộp phạt 1.000.000 đồng.",
    "Điều 5. Tiền điện, tiền nước thu đúng số ghi trên hóa đơn nhà cung cấp.",
    "Điều 6. Hết hạn thuê, Bên A trả lại tiền cọc trong 07 ngày sau khi trừ tiền điện nước còn "
    "thiếu.",
]


def _pdf_font(bold: bool) -> str:
    name = "Contract-Bold" if bold else "Contract"
    for candidate in _FONTS[bold]:
        try:
            pdfmetrics.registerFont(TTFont(name, candidate))
            return name
        except TTFError:
            continue
    raise RuntimeError("No usable font found.")


def draw_pdf(path: Path) -> None:
    regular, bold = _pdf_font(False), _pdf_font(True)
    pdfmetrics.registerFontFamily(regular, normal=regular, bold=bold)
    body = ParagraphStyle("body", fontName=regular, fontSize=12, leading=17, spaceAfter=5)
    center = ParagraphStyle("center", parent=body, alignment=TA_CENTER, spaceAfter=0)
    title = ParagraphStyle("title", parent=center, fontName=bold, fontSize=16, leading=24)

    story = [
        Paragraph("<b>CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM</b>", center),
        Paragraph("Độc lập - Tự do - Hạnh phúc", center),
        Spacer(1, 7 * mm),
        Paragraph(PDF_TITLE, title),
        Paragraph("(Bản minh họa, mọi thông tin đều là giả định)", center),
        Spacer(1, 5 * mm),
        *(Paragraph(line, body) for line in PDF_PARTIES),
        Spacer(1, 2 * mm),
        *(
            Paragraph(f"<b>Điều {number}. {heading}.</b> {text}", body)
            for number, (heading, text) in enumerate(PDF_CLAUSES, start=1)
        ),
        Spacer(1, 6 * mm),
        Table(
            [
                [Paragraph("<b>ĐẠI DIỆN BÊN A</b>", center), Paragraph("<b>BÊN B</b>", center)],
                [Spacer(1, 14 * mm), ""],
                [Paragraph("Nguyễn Minh Quân", center), Paragraph("Trần Thu Hà", center)],
            ]
        ),
    ]
    document = SimpleDocTemplate(
        str(path), pagesize=A4, title="Synthetic sample lease", author="LeaseLens AI",
        leftMargin=24 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=16 * mm,
        invariant=True,
    )  # fmt: skip
    document.build(story)


def _image_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in _FONTS[bold]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("No usable font found.")


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines = [""]
    for word in text.split():
        candidate = f"{lines[-1]} {word}".strip()
        if font.getlength(candidate) <= width:
            lines[-1] = candidate
        else:
            lines.append(word)
    return lines


def draw_photo(path: Path) -> None:
    """A printed page on a desk: slightly rotated, unevenly lit, with a little sensor grain."""
    page = Image.new("RGB", (1080, 1190), "#fbfaf6")
    draw = ImageDraw.Draw(page)
    regular, bold = _image_font(30), _image_font(38, bold=True)
    draw.text((540, 96), PHOTO_TITLE, font=bold, fill="#1c1c1e", anchor="mm")
    draw.text((540, 144), "(Bản minh họa, thông tin giả định)", font=_image_font(24),
              fill="#3a3a3c", anchor="mm")  # fmt: skip
    y = 200
    for paragraph in PHOTO_LINES:
        for line in _wrap(paragraph, regular, 920):
            draw.text((80, y), line, font=regular, fill="#1c1c1e")
            y += 42
        y += 12
    for x, label in ((290, "BÊN A"), (790, "BÊN B")):
        draw.text((x, y + 34), label, font=_image_font(30, bold=True), fill="#1c1c1e", anchor="mm")

    size = (1240, 1370)
    mask = Image.new("L", size, 0)
    mask.paste(255, (80, 90, 80 + page.width, 90 + page.height))
    sheet = Image.new("RGB", size, "#fbfaf6")
    sheet.paste(page, (80, 90))
    turn = {"angle": 1.1, "resample": Image.Resampling.BICUBIC}
    mask, sheet = mask.rotate(**turn), sheet.rotate(**turn, fillcolor="#fbfaf6")

    photo = Image.new("RGB", size, "#6f665b")
    shadow = ImageChops.offset(mask, 10, 14).filter(ImageFilter.GaussianBlur(14))
    photo.paste("#3f3932", (0, 0), shadow.point(lambda value: value * 6 // 10))
    photo.paste(sheet, (0, 0), mask)

    light = Image.linear_gradient("L").rotate(90).resize(size).point(lambda v: 214 + v * 41 // 255)
    photo = ImageChops.multiply(photo, Image.merge("RGB", (light, light, light)))
    grain = Image.frombytes("L", (310, 343), random.Random(7).randbytes(310 * 343))
    grain = grain.resize(size, Image.Resampling.BICUBIC).point(lambda v: 247 + v * 8 // 255)
    photo = ImageChops.multiply(photo, Image.merge("RGB", (grain, grain, grain)))
    photo.filter(ImageFilter.GaussianBlur(0.4)).save(path, optimize=True)


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_pdf(OUTPUT_DIR / PDF_NAME)
    draw_photo(OUTPUT_DIR / PHOTO_NAME)
    for name in (PDF_NAME, PHOTO_NAME):
        print(OUTPUT_DIR / name)
