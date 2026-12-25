import logging
import unicodedata

import pytest

from src.pii_redactor import redact_pii, restore_pii

PARTY = """Bên A (Bên cho thuê): Ông Nguyễn Văn Mẫu
CCCD: 079012345678, cấp ngày 01/02/2021
Điện thoại: 0912 345 678, email: mau.nguyen@example.com
STK: 19030000001234 tại ngân hàng
Bên B (Bên thuê): TRẦN THỊ VÍ DỤ, CMND số 025123456, SĐT +84 38 765 4321"""


def test_masks_every_pii_type():
    text, report = redact_pii(PARTY)
    raw = ["Nguyễn Văn Mẫu", "079012345678", "0912 345 678", "mau.nguyen", "19030000001234",
           "TRẦN THỊ VÍ DỤ", "025123456", "38 765 4321"]  # fmt: skip
    assert not [value for value in raw if value in text]
    assert report.counts == {"EMAIL": 1, "BANK_ACCOUNT": 1, "CCCD": 2, "PHONE": 2, "NAME": 2}
    assert report.total == 8
    assert "cấp ngày 01/02/2021" in text


@pytest.mark.parametrize(
    "text",
    [
        "Giá thuê 3.500.000 đồng/tháng, đặt cọc 7.000.000đ.",
        "Tiền cọc là 150000000 đồng, trả trong 05 ngày.",
        "Tổng cộng 123.456.789 VNĐ cho 12 tháng.",
        "Phạt 1000000 đồng, tiền điện 3.500 đồng/kWh, nước 15.000 đ/m³.",
        "Thời hạn từ ngày 01/09/2026 đến 31-08-2027, ký ngày 05-07-2026 lúc 10 giờ.",
        "Chuyển vào tài khoản ngân hàng số tiền 3.500.000 đồng trước ngày 05.",
        "Chuyển vào tài khoản số tiền 12.500.000 mỗi quý.",
        "Bản sao CCCD và tiền cọc 150.000.000 đồng.",
        "Theo Luật Nhà ở số 27/2023/QH15 và Điều 172.",
        "Bên A (Bên cho thuê): Có trách nhiệm sửa chữa.",
        "BÊN B THANH TOÁN TIỀN THUÊ ĐÚNG HẠN",
        "Nhà tại Bà Rịa Vũng Tàu, phòng số 201, diện tích 25 m².",
        "Bên A (Bên cho thuê): [TÊN BÊN A], CCCD: [SỐ CCCD]",
    ],
)
def test_money_dates_and_ordinary_text_are_untouched(text):
    assert redact_pii(text) == (text, redact_pii("")[1])


@pytest.mark.parametrize(
    "phone",
    ["0321234567", "0561234567", "0761234567", "0861234567", "091.234.5678", "0912-345-678",
     "+84912345678", "(+84) 912 345 678", "84912345678", "02838123456"],
)  # fmt: skip
def test_phone_formats(phone):
    text, report = redact_pii(f"Liên hệ {phone} để xem phòng.")
    assert text == "Liên hệ [PHONE_1] để xem phòng."
    assert report.counts == {"PHONE": 1}


def test_identity_numbers():
    assert redact_pii("CCCD: 079 012 345 678.")[0] == "CCCD: [CCCD_1]."
    assert redact_pii("Khách 001099012345 đã ký")[0] == "Khách [CCCD_1] đã ký"
    assert redact_pii("Căn cước công dân số 079012345678")[1].counts == {"CCCD": 1}


@pytest.mark.parametrize(
    "line",
    [
        "STK 0071000123456",
        "Số tài khoản: 0071 0001 23456",
        "tài khoản ngân hàng VCB: 0071000123456",
    ],
)
def test_bank_accounts(line):
    text, report = redact_pii(line)
    assert text.endswith("[BANK_ACCOUNT_1]")
    assert report.counts == {"BANK_ACCOUNT": 1}


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Ông/Bà: Lê Thị Thử", "Ông/Bà: [NAME_1]"),
        ("Họ và tên: Phạm Minh Thử, sinh năm 1990", "Họ và tên: [NAME_1], sinh năm 1990"),
        ("Họ và tên: Phạm Minh Thử Sinh năm: 1990", "Họ và tên: [NAME_1] Sinh năm: 1990"),
        ("Bên A (Bên cho thuê): Bà Lê Thị Thử", "Bên A (Bên cho thuê): Bà [NAME_1]"),
        ("BÊN B (BÊN THUÊ): Đỗ Thử Nghiệm", "BÊN B (BÊN THUÊ): [NAME_1]"),
        ("Đại diện: ông Vũ Đình Thử", "Đại diện: ông [NAME_1]"),
        ("do ông Vũ Đình Thử làm chủ", "do ông [NAME_1] làm chủ"),
    ],
)
def test_party_names(line, expected):
    assert redact_pii(line)[0] == expected


def test_repeated_values_share_a_placeholder():
    text, report = redact_pii(
        "Họ và tên: Lê Thị Thử, 0912345678\nKý tên\nLÊ THỊ THỬ (0912.345.678)"
    )
    assert text == "Họ và tên: [NAME_1], [PHONE_1]\nKý tên\n[NAME_1] ([PHONE_1])"
    assert report.counts == {"PHONE": 2, "NAME": 2}


def test_decomposed_unicode_is_handled():
    text, _ = redact_pii(unicodedata.normalize("NFD", "Họ và tên: Nguyễn Văn Mẫu"))
    assert text == "Họ và tên: [NAME_1]"


def test_restore_and_idempotence():
    text, report = redact_pii(PARTY)
    assert restore_pii(text, report) == PARTY
    again, second = redact_pii(text)
    assert again == text
    assert second.total == 0
    assert restore_pii("[NAME_9]", report) == "[NAME_9]"


def test_report_never_exposes_raw_values(caplog):
    with caplog.at_level(logging.DEBUG):
        _, report = redact_pii(PARTY)
    exposed = repr(report) + str(report) + report.model_dump_json() + caplog.text
    assert "079012345678" not in exposed
    assert "Mẫu" not in exposed
