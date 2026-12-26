"""Synthetic contracts for the UI. None of them is part of the evaluation dataset.

Names, ID numbers, phone numbers and accounts are invented, and they are here on purpose: loading a
sample shows what the PII redactor masks.
"""

TEXT_SAMPLES = [
    {
        "id": "deposit_entry",
        "label": "Studio lease, deposit and entry",
        "kind": "risky",
        "text": """HỢP ĐỒNG THUÊ CĂN HỘ STUDIO
Bên A (Bên cho thuê): Ông Nguyễn Minh Quân, CCCD 079098001234, điện thoại 0900 112 233
Nhận tiền thuê qua STK 0123456789, chủ tài khoản: Nguyễn Minh Quân
Bên B (Bên thuê): Bà Trần Thu Hà, CCCD 079203005678, điện thoại 0900 445 566
Điều 1. Căn studio số 7A, rộng 25 m², thời hạn thuê một năm tính từ 01/02/2027.
Điều 2. Giá thuê 5.200.000 đồng/tháng, chuyển khoản trước ngày 05, không đổi trong năm đầu.
Điều 3. Bên B đặt cọc 10.400.000 đồng. Việc hoàn cọc do Bên A tự cân nhắc khi Bên B dọn đi, Bên B không có quyền khiếu nại.
Điều 4. Bên A có chìa khóa dự phòng và được vào căn hộ bất cứ khi nào thấy cần, không phải hẹn trước với Bên B.
Điều 5. Điện và nước trả theo hóa đơn của nhà cung cấp.
Điều 6. Lúc trả nhà, Bên B chịu toàn bộ chi phí sơn lại tường đã phai màu và thay rèm đã cũ do sử dụng lâu ngày.""",
    },
    {
        "id": "rent_registration",
        "label": "Shared room, rent and registration",
        "kind": "risky",
        "text": """GIẤY THỎA THUẬN Ở TRỌ
Bên A (Chủ trọ): Bà Lê Ngọc Mai, CCCD 079185004321, ĐT 0900 778 899
Bên B (Người thuê): Anh Phạm Gia Huy, CCCD 079204008765, ĐT 0900 223 344
1. Phòng gác lửng số 12, ở tối đa ba người, thuê từ 10/01/2027 đến 09/07/2027.
2. Tiền phòng 2.900.000 đồng/tháng. Chủ trọ có thể nâng giá giữa kỳ, mức tăng dán ở cổng là có hiệu lực ngay.
3. Điện 4.200 đồng một số, chủ trọ không đưa hóa đơn của điện lực cho người thuê xem.
4. Khu trọ không nhận làm tạm trú. Người thuê tự đi khai báo sẽ bị thu thêm 800.000 đồng.
5. Ai vi phạm nội quy bị phạt tiền, số tiền do chủ trọ quyết định theo từng lần.
6. Hai bên muốn kết thúc sớm thì nói trước một tháng.""",
    },
    {
        "id": "fair_strict",
        "label": "Strict but fair lease",
        "kind": "fair",
        "text": """HỢP ĐỒNG THUÊ PHÒNG
Bên A (Bên cho thuê): Ông Đỗ Quang Vinh, CCCD 079088002468, điện thoại 0900 556 677
Bên B (Bên thuê): Bà Vũ Khánh Linh, CCCD 079201001357, điện thoại 0900 889 900
Điều 1. Phòng 2B rộng 18 m², thuê trọn 12 tháng kể từ 01/03/2027, giá 3.300.000 đồng/tháng cố định cho đến khi hết hạn.
Điều 2. Bên B đặt cọc 3.300.000 đồng, nhận lại đủ trong vòng 07 ngày sau khi bàn giao phòng. Nếu Bên B bỏ đi trước hạn mà không báo trước 30 ngày thì mất tiền cọc.
Điều 3. Nếu Bên A lấy lại phòng trái luật thì trả lại cọc và đền thêm đúng số tiền cọc đó.
Điều 4. Điện nước thu đúng bằng số tiền trên hóa đơn hằng tháng, có gửi ảnh hóa đơn.
Điều 5. Bên A muốn vào phòng phải hẹn trước và được Bên B đồng ý, trừ lúc có cháy hoặc vỡ ống nước.
Điều 6. Bên B đền theo giá sửa chữa thực tế nếu làm hỏng thiết bị. Đồ đạc cũ đi do dùng bình thường thì không phải đền.
Điều 7. Bên A nộp hồ sơ tạm trú cho Bên B trong tuần đầu tiên.""",
    },
]

FILE_SAMPLES = [
    {
        "id": "pdf_risky",
        "label": "Printed lease with PII",
        "kind": "risky",
        "source_type": "pdf",
        "url": "/samples/sample_risky_lease.pdf",
    },
    {
        "id": "photo_risky",
        "label": "Photo of a printed lease",
        "kind": "risky",
        "source_type": "image",
        "url": "/samples/sample_lease_photo.png",
    },
]
