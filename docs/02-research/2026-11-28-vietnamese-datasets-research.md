# Deep Research: Nguồn Dataset Tiếng Việt Mở Cho ShopSafe Copilot (`ml/`)

- **Ngày nghiên cứu:** 28/11/2026
- **Phạm vi:** Tìm và xác minh các bộ dữ liệu tiếng Việt công khai, hợp pháp (tuân thủ Điều 11–12 Thể lệ MoMo Tech Contest 2026) cho 2 bài toán của Người 1 (`ml/`):
  1. **Seeding / Spam Review Detection** (`seeding_detector.onnx` — 2 lớp: `authentic` vs `seeding`)
  2. **Shopping Scam & Phishing Text Detection** (`scam_detector.onnx` — 4 lớp: `clean`, `deposit_scam`, `off_platform_lure`, `impersonation`)

---

## 1. TL;DR

**CÓ** bộ dữ liệu tiếng Việt thật, chất lượng học thuật và có giấy phép rõ ràng cho cả hai hướng — đặc biệt là **UIT-ViSpamReviews** (`19,870` đánh giá TMĐT Việt Nam thật) và **Vietnamese SMS Phishing Dataset** (`2,991` tin nhắn thật 100% ẩn danh PII, giấy phép `CC-BY-4.0`, cập nhật tháng 08/2026). Tuy nhiên, **chưa có dataset mở có giấy phép hợp lệ nào phủ riêng kịch bản "lừa cọc hàng" (`deposit_scam`) và "dụ giao dịch ngoài sàn" (`off_platform_lure`)** trên mạng xã hội Việt Nam. Chiến lược tối ưu nhất để ăn điểm Ban Giám khảo là **Hybrid (Dữ liệu thật làm lõi + Synthetic có kiểm soát lấp đúng 2 khoảng trống nhãn còn thiếu)**.

---

## 2. Background

Theo Spec kiến trúc [2026-11-28-shopsafe-copilot-design.md](../superpowers/specs/2026-11-28-shopsafe-copilot-design.md), Người 1 cần huấn luyện 2 mô hình `xlm-roberta-base` (xuất ONNX INT8) trước hạn **03/12/2026**.

Theo **Điều 11 & 12 Thể lệ MoMo Tech Contest 2026**, mọi dữ liệu sử dụng phải đáp ứng 3 điều kiện bắt buộc:
1. Có quyền sử dụng hợp pháp (ưu tiên giấy phép mở rõ ràng như `MIT`, `CC-BY-4.0`, `BSD-3-Clause`; tránh repo không có file `LICENSE`).
2. Tuân thủ pháp luật về bảo vệ dữ liệu cá nhân (**không chứa PII thật** như SĐT, STK, CCCD chưa ẩn danh).
3. Khai báo minh bạch nguồn dữ liệu, phạm vi sử dụng và căn cứ được phép dùng trong `README.md`.

---

## 3. Key Findings (Đã xác minh trực tiếp qua API & file CSV ngày 28/11/2026)

### A. Nhóm Dataset cho Bài toán 1: Phát hiện Review Seeding / Spam TMĐT

#### 1. **UIT-ViSpamReviews / ViSpamDetection v2** *(Dữ liệu thật — Khuyên dùng làm lõi chính)*
- **Nguồn xác minh:**
  - Bản chính thức tác giả (UIT, ĐH CNTT TP.HCM): `sonlam1102/vispamdetection2` trên Hugging Face (`gated=auto`, duyệt tự động 1 click, **`license: MIT`**, cập nhật **28/01/2026**).
  - Bản mirror không gate: `visolex/ViSpamReviews` trên Hugging Face (`gated=False`, file `ViSpamReviews.csv`, cập nhật **21/06/2025**).
  - Bản SEACrowd: `SEACrowd/vispamreviews` trên Hugging Face (`gated=False`, `license: cc-by-nc-4.0`, cập nhật 24/06/2024 — *lưu ý cũ hơn 2 năm*).
- **Quy mô xác minh thực tế từ `ViSpamReviews.csv`:**
  - Tổng cộng **19,870 đánh giá thật** từ các sàn TMĐT Việt Nam (Shopee, Tiki, Lazada).
  - Chia sẵn: `train = 14,306` | `dev = 1,590` | `test = 3,974`.
  - Phân bố nhãn nhị phân (`Label`): `0 (NO-SPAM) = 14,609` (~73.5%) | `1 (SPAM) = 5,261` (~26.5%).
  - Phân bố nhãn chi tiết (`SpamLabel`):
    - `0` (Đánh giá thật): `14,609`
    - `1` (`SPAM-1` — Review giả / Seeding): **`282`** *(rất ít!)*
    - `2` (`SPAM-2` — Chỉ khen shop/giao hàng, chưa dùng sản phẩm): `1,533`
    - `3` (`SPAM-3` — Nội dung vô nghĩa / cày xu / không liên quan): `3,446`
- **Lưu ý quan trọng khi xem mẫu thật:**
  - `SpamLabel=1` có các mẫu chuẩn seeding (`"Chất lượng sản phẩm tuyệt vời \nĐóng gói sản phẩm chắc chắn\nShop phục vụ rất thích"`), `SpamLabel=2` là mẫu chưa dùng đã đánh giá (`"chưa dùng nên chưa biết chất lượng thế nào..."`), `SpamLabel=3` là spam ký tự/cày xu (`"Dhnxncbc..."`).
  - **Cảnh báo giấy phép:** Bản `sonlam1102/vispamdetection2` gắn nhãn **`MIT`** trên HF (an toàn pháp lý nhất, chỉ cần bấm chấp nhận điều khoản miễn phí 1 lần bằng tài khoản HF); bản `SEACrowd` là `CC-BY-NC-4.0` (chỉ phi thương mại — vẫn phù hợp cuộc thi nghiên cứu/sinh viên); bản `visolex/ViSpamReviews` không khai báo tag license trực tiếp nên ưu tiên lấy từ `sonlam1102/vispamdetection2` hoặc trích dẫn giấy phép gốc UIT.

---

### B. Nhóm Dataset cho Bài toán 2: Phát hiện Lừa Đảo Mua Sắm & Phishing Tiếng Việt

#### 2. **Quality-Assured Vietnamese SMS Phishing Dataset** *(Dữ liệu thật — Khuyên dùng làm lõi cho `clean` & `impersonation`)*
- **Nguồn xác minh:** `trannguyenthaituan/vietnamese_sms_dataset` trên Hugging Face (`gated=False`, **`license: cc-by-4.0`**, cập nhật **07/08/2026** — *rất mới!*).
- **Quy mô xác minh thực tế từ CSV:**
  - `train.csv`: **2,394 tin nhắn** (`label=0 HAM: 1,754` | `label=1 SPAM/Phishing: 640`).
  - `test.csv`: **597 tin nhắn** (`label=0 HAM: 439` | `label=1 SPAM/Phishing: 158`).
  - Tổng cộng **2,991 tin nhắn SMS thật** ở Việt Nam (đã có sự đồng ý của người đóng góp và đối chiếu với tập 50,000 URL của dự án Chống Lừa Đảo).
- **Điểm cực mạnh cho Điều 11–12 MoMo Tech Contest:**
  - **100% đã ẩn danh PII** bằng các token chuẩn hóa (`[PHONE]`, `[BANK_ACC]`, `[MONEY]`, `[NUMBER]`, `[DATE]`, `[TIME]`).
  - Chứa rất nhiều tin nhắn **giả mạo ngân hàng/tổ chức thật bằng tiếng Việt không dấu** (ví dụ thực tế trong file: `"Tai khoan cua ban dang duoc dang nhap tren thiet bi khac... https://vietcombank.vn-gll.top"`, `"(ACB) Chung toi phat hien tai khoan cua ban... https://acb.i-pay.vip"`, `"VIETINBANK: dang nhap vao vietinbamk.com"`).
- **Giới hạn đã phát hiện:**
  - Chỉ là nhãn **nhị phân** (`0 = HAM`, `1 = SPAM/Phishing`) — trong `label=1` có lẫn cả spam quảng cáo/tôn giáo không phải phishing tài chính (ví dụ tin về COVID/video link), nên cần lọc nhẹ bằng từ khóa tài chính/link/OTP khi ánh xạ sang lớp `impersonation`.
  - **Không có** dữ liệu kịch bản `deposit_scam` (lừa cọc Facebook/Chợ Tốt) hay `off_platform_lure` (dụ hủy đơn sàn sang Zalo).

#### 3. **`hoangvt2501/data_scam` trên GitHub (29 nhóm kịch bản lừa đảo VN)** *(KHÔNG KHUYÊN DÙNG — Rủi ro pháp lý)*
- **Nội dung:** Mô tả 29 nhóm kịch bản lừa đảo VN (đặt bàn, đặt phòng, giả sàn TMĐT, giả shipper, giả công an...).
- **Lý do loại trừ:**
  - Kiểm tra trực tiếp file `LICENSE` trên GitHub trả về **HTTP 404 (Không có giấy phép mở)** — vi phạm yêu cầu minh bạch quyền sử dụng hợp pháp tại Điều 11–12 Thể lệ.
  - README tự xác nhận là dữ liệu pha trộn giữa dịch thuật + sinh tổng hợp, không ưu việt hơn bộ synthetic tự kiểm soát của team.

#### 4. **Khoảng trống dữ liệu thực tế (Confirmed Gap)**
- Không tìm thấy bộ dữ liệu công khai có giấy phép mở nào tại Việt Nam (trên Hugging Face, Kaggle, GitHub) chứa hội thoại/bài đăng **lừa cọc mua bán đồ cũ/TMĐT (`deposit_scam`)** và **dụ chuyển khoản ngoài sàn (`off_platform_lure`)** đã làm sạch PII.

---

### C. Bonus cho Người 2 (`backend/` Security Engine) & Mở Rộng

#### 5. **ChongLuaDao Phishing Blocklist & PhishVN**
- **`elliotwutingfeng/ChongLuaDao-Phishing-Blocklist`** (GitHub, **`BSD-3-Clause`**, cập nhật hằng ngày): Cung cấp file `urls.txt` tổng hợp danh sách domain lừa đảo từ Chống Lừa Đảo — Người 2 có thể nạp thêm vào *Security Engine* làm lớp kiểm tra danh sách đen thật (bên cạnh bộ luật typosquatting).
- **`PhishVN`** (GitHub + Mendeley Data `DOI: 10.17632/b97hxbxtpd.5`, 2026): Hơn 53,000 URL phishing Việt Nam có gắn nhãn kịch bản giả mạo — hữu ích nếu sau vòng sơ loại team muốn nâng cấp mô hình phân loại URL riêng.

---

## 4. Analysis — Chiến Lược Dữ Liệu Tối Ưu Cho ShopSafe Copilot

Việc kết hợp **Dữ liệu thật (Real Open Data)** + **Dữ liệu tổng hợp có mục tiêu (Targeted Synthetic Augmentation)** mạnh hơn hẳn dùng thuần synthetic hoặc thuần 1 dataset:

| Model | Nguồn Dữ Liệu Thật (Lõi) | Phần Bổ Sung Synthetic (`generate_dataset.py`) | Lý Do & Lợi Thế Khi Trình Bày Slide |
| :--- | :--- | :--- | :--- |
| **Model 1: `seeding_detector.onnx`** *(2 lớp: `authentic`, `seeding`)* | **`sonlam1102/vispamdetection2`** (UIT-ViSpamReviews, `MIT`, **19,870 review TMĐT thật**: `Label=0` → `authentic`, `Label=1` → `seeding`) | Bổ sung **~1,000–1,500 mẫu synthetic** cho riêng mẫu `SPAM-1` (seeding 5 sao rập khuôn/buff đơn hiện đại) vì `SPAM-1` trong dữ liệu gốc chỉ có **282 mẫu** (1.4%). | Huấn luyện & đánh giá trên **test set thật 3,974 review Shopee/Tiki/Lazada** (chỉ số F1 thuyết phục tuyệt đối với BGK!), đồng thời không bị yếu ở kịch bản #2 (seeding 5 sao khen rập khuôn). |
| **Model 2: `scam_detector.onnx`** *(4 lớp: `clean`, `deposit_scam`, `off_platform_lure`, `impersonation`)* | **`trannguyenthaituan/vietnamese_sms_dataset`** (`CC-BY-4.0`, 100% ẩn danh PII, **2,991 tin nhắn thật**):<br>• `label=0` → bổ sung vào `clean`<br>• `label=1` (lọc mẫu phishing tài chính/link/OTP) → bổ sung vào `impersonation` | Giữ bộ **synthetic có kiểm soát** (đã chia theo `group_id` chống rò rỉ) cho 2 lớp không có dataset mở (`deposit_scam`, `off_platform_lure`) và bổ sung ngữ cảnh chat mua sắm cho `clean` & `impersonation`. | Vừa có **dữ liệu phishing ngân hàng/ví thật 2026** (có nhiều tiếng Việt không dấu khớp hoàn hảo với `xlm-roberta-base`), vừa bao phủ trọn vẹn 4 kịch bản demo mà vẫn 100% sạch pháp lý. |

**Lưu ý kỹ thuật nhỏ cần xử lý khi nạp dữ liệu thật:**
1. File CSV của `trannguyenthaituan/vietnamese_sms_dataset` có ký tự **UTF-8 BOM (`\ufeffmessage`)** ở tên cột đầu tiên — khi đọc bằng Python bắt buộc mở với `encoding="utf-8-sig"`.
2. Trong `trannguyenthaituan/vietnamese_sms_dataset`, các giá trị nhạy cảm có dạng `[PHONE]`, `[BANK_ACC]`, `[MONEY]` — nên giữ nguyên một nửa và thay ngẫu nhiên một nửa bằng số tiền/tài khoản giả lập (ví dụ `500k`, `MB Bank`) để model không bị "học vẹt" cứ thấy dấu ngoặc vuông `[MONEY]` mới đoán là lừa đảo!
3. Với `ViSpamReviews`, cần giữ nguyên **split `train` / `test` chính thức** (đặc biệt tách biệt hoàn toàn tập `test` thật khi chấm điểm benchmark để báo cáo F1 trung thực trên Slide).

---

## 5. Open Questions

1. Bạn có muốn mình **nâng cấp luôn `ml/data/`** thêm 1 script `ml/data/prepare_hybrid_dataset.py` (tải trực tiếp `visolex/ViSpamReviews` hoặc `sonlam1102/vispamdetection2` + `trannguyenthaituan/vietnamese_sms_dataset`, xử lý BOM + thay thế token `[MONEY]`/`[PHONE]` ngẫu nhiên + trộn với bộ synthetic hiện có, giữ nguyên tập test thật để báo cáo F1)?
2. Tài khoản Hugging Face của bạn đã chấp nhận điều khoản `sonlam1102/vispamdetection2` (`MIT`, 1-click) chưa, hay muốn dùng `visolex/ViSpamReviews` (tải trực tiếp không cần token) + trích dẫn giấy phép gốc UIT trong `ml/README.md`?

---

## 6. Sources

1. **UIT-ViSpamReviews v2 (Official MIT Release):** `https://huggingface.co/datasets/sonlam1102/vispamdetection2` — Cập nhật: 28/01/2026 — Giấy phép: `MIT` (`gated=auto`) — Nguồn: Son T. Luu et al., UIT VNU-HCM (Paper: `arXiv:2207.14636`, `arXiv:2405.13292`).
2. **ViSpamReviews (Ungated CSV Mirror):** `https://huggingface.co/datasets/visolex/ViSpamReviews` — Cập nhật: 21/06/2025 — `19,870` dòng đã xác minh trực tiếp.
3. **SEACrowd ViSpamReviews:** `https://huggingface.co/datasets/SEACrowd/vispamreviews` — Cập nhật: 24/06/2024 — Giấy phép: `CC-BY-NC-4.0`.
4. **Quality-Assured Vietnamese SMS Phishing Dataset (Official Release):** `https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset` — Cập nhật: 07/08/2026 — Giấy phép: `CC-BY-4.0` — `2,991` tin nhắn thật ẩn danh PII (`2,394 train` + `597 test`), đã xác minh trực tiếp.
5. **ChongLuaDao Phishing Blocklist:** `https://github.com/elliotwutingfeng/ChongLuaDao-Phishing-Blocklist` — Cập nhật hằng ngày — Giấy phép: `BSD-3-Clause` (nguồn gốc: Chống Lừa Đảo `chongluadao.vn`).
6. **PhishVN Dataset (2026):** Mendeley Data `DOI: 10.17632/b97hxbxtpd.5` — Hơn 53,000 URL phishing tiếng Việt (tham khảo cho mở rộng URL Security Engine).
7. **`hoangvt2501/data_scam` (Loại trừ vì thiếu LICENSE):** `https://github.com/hoangvt2501/data_scam` — Kiểm tra trực tiếp ngày 28/11/2026: không có file `LICENSE` (404).
