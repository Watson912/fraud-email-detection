# Project brief: OfferCheck (job scam detector)

## Context
- Hackathon: Arbiter Hacks V1 (Devpost). Track: General (no theme; judged on
  technical execution 35%, innovation 25%, completeness/polish 25%, demo clarity 15%).
- Deadline: Dec 20, 2026, 9:00pm PST (Dec 21, 12:00 noon Vietnam time). Solo builder, CS student, ML background.

## Goal
Web app where a user pastes a job/recruitment message (email, Zalo, LinkedIn,
Telegram) and gets a scam-risk score plus plain-language reasons.

## Core design
1. ML classifier on message text.
   - Baseline: TF-IDF + Logistic Regression (fast, interpretable, top-weighted words).
   - Compare against one other model; keep whichever is clearly better.
   - Data: Kaggle "Fake Job Postings" (~18k labeled) + a small hand-collected
     set of chat-style scam messages.
2. Rule-based red-flag checker (for explanations):
   upfront deposit/fee requests, unrealistic pay, move to Telegram/WhatsApp
   interviews, free-email domains (gmail) instead of company domain,
   shortened/odd links, urgency pressure, vague company info.
3. Output: risk score + list of triggered reasons + confidence level.

## Human-in-the-loop (important design principle)
- App assists the decision; it never gives a final verdict.
- Low-confidence results say "uncertain, verify yourself" with steps
  (check company on LinkedIn, verify email domain, never pay upfront).
- "Report wrong result" button collects feedback for later retraining.
- Reason: false positives can cost someone a real job; false negatives can
  cost money; scam tactics keep changing.

## Stack / deployment
- Python: pandas, scikit-learn, joblib, managed with uv.
- Web UI: Streamlit.
- Deploy free: Streamlit Community Cloud.

## Outline

### Các phần của dự án
1. Dữ liệu: bộ Real / Fake Job Posting trên Kaggle, làm sạch và phân tích (EDA).
2. Mô hình ML: học từ dữ liệu, cho ra xác suất tin là lừa đảo.
3. Cờ đỏ (rules): các luật bắt dấu hiệu lừa đảo, mỗi luật có câu giải thích.
4. Chấm điểm: gộp kết quả ML và rules thành điểm rủi ro Low / Medium / High.
5. Web app: giao diện Streamlit để dán tin và xem kết quả.
6. Bài nộp: repo GitHub, link demo, video 2–3 phút, bài mô tả trên Devpost.

### Bước 1: Chuẩn bị (thứ Năm 17/12)
- [ ] Đăng ký Devpost, chọn General track
- [ ] Tạo repo GitHub public tên offercheck
- [ ] Cài Python, pandas, scikit-learn, streamlit, joblib
- [ ] Tải bộ dữ liệu từ Kaggle

### Bước 2: Dữ liệu và EDA (thứ Năm 17/12)
- [ ] Đọc file, xem các cột, đếm số tin thật và tin giả
- [ ] Xử lý giá trị thiếu, bỏ dòng trùng
- [ ] Gộp các cột văn bản thành một cột text
- [ ] Vẽ 3–4 biểu đồ EDA để dùng trong video và README

### Bước 3: Mô hình ML (thứ Sáu 18/12)
- [ ] Chia train/test 80/20 kiểu stratified
- [ ] Chạy baseline (DummyClassifier)
- [ ] Train TF-IDF + Logistic Regression (class_weight="balanced")
- [ ] So sánh thêm một model khác
- [ ] Đánh giá bằng precision, recall, F1 (không dùng accuracy)
- [ ] Chọn ngưỡng ưu tiên recall, lưu model bằng joblib

### Bước 4: Cờ đỏ và chấm điểm (thứ Sáu 18/12)
- [ ] Viết 8+ luật: đòi phí, liên hệ qua Telegram/WhatsApp, email cá nhân, lương bất thường, thúc ép gấp, xin thông tin nhạy cảm, lừa đảo bằng séc, thiếu thông tin công ty
- [ ] Gộp điểm ML và rules thành điểm 0–100, chia Low / Medium / High
- [ ] Thử với 5–10 tin mẫu tự viết

### Bước 5: Web app (thứ Bảy 19/12)
- [ ] Ô dán tin tuyển dụng và nút kiểm tra
- [ ] Hiển thị điểm rủi ro, cờ đỏ, từ đáng ngờ
- [ ] 2 nút ví dụ: một tin lừa đảo, một tin thật
- [ ] Tab “How it works”: kết quả model và biểu đồ
- [ ] Deploy lên Streamlit Community Cloud, thử trên điện thoại

### Bước 6: Hoàn thiện và nộp (Chủ nhật 20/12)
- [ ] Sửa lỗi, làm đẹp giao diện
- [ ] Viết README bằng tiếng Anh
- [ ] Quay video 2–3 phút, đăng YouTube ở chế độ Public
- [ ] Viết bài mô tả trên Devpost (what it does, how it was built, next steps)
- [ ] Nộp bài tối Chủ nhật; sáng thứ Hai 21/12 chỉ để dự phòng

### Kiểm tra trước khi nộp
- [ ] Repo đang public, có README
- [ ] Link demo mở được
- [ ] Link video xem được khi không đăng nhập
- [ ] Đã chọn đúng General track

## Constraints
- Defensive use only: detection and user protection. Do not generate scam content.
- Prioritize a finished, polished demo over extra features.
- Report accuracy honestly, including limitations.
