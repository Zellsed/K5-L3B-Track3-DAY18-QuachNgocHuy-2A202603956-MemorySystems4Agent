# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Quách Ngọc Huy
- MSSV: 2A202603956
- Link repo và commit code đã chạy: `https://github.com/Zellsed/K5-L3B-Track3-DAY18-QuachNgocHuy-2A202603956-MemorySystems4Agent` (nhánh `main`, base commit `fab9df1`)
- Python, hệ điều hành, lệnh cài đặt và chạy:
  - Hệ điều hành: Windows
  - Python: `3.13.4`
  - Cài đặt dependency: `python -m pip install -r lab/config/requirements.txt`
  - Kiểm tra file khóa: `python lab/tools/check_frozen.py`
  - Chạy test cố định: `python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt`
  - Chạy test cá nhân: `python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt`
  - Chạy toàn bộ test: `python lab/tools/test_lab.py -q`
  - Chạy benchmark: `python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt`

## Thiết kế CP1–CP3

- **Estimator dùng chung (`estimate_tokens` trong `lab/src/memory_store.py`)**: chuẩn hóa khoảng trắng qua `normalize_text(text)`, trả về `0` nếu rỗng/toàn khoảng trắng, và ước lượng `(len(cleaned) + 3) // 4` (tối thiểu `1` cho chuỗi có nội dung). Cả `BaselineAgent`, `AdvancedAgent`, và `CompactMemoryManager` đều dùng chung hàm này.
- **Lưu trữ `User.md` và tách user (`UserProfileStore` trong `lab/src/memory_store.py`)**:
  - `_sanitize_user_id` từ chối chuỗi rỗng hoặc chứa `/`, `\`, `..`, `:`, `\x00` bằng `ValueError`, chuẩn hóa ký tự đặc biệt và gắn mã băm ngắn nếu cần để không hai user hợp lệ nào dùng chung file. `path_for` kiểm tra `candidate.is_relative_to(root)` trước khi trả về `<root_dir>/<safe_id>/User.md`.
  - Hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện, trả `bool`), `file_size` (byte UTF-8), cùng `read_facts` / `upsert_facts` lưu dưới dạng danh sách Markdown `- **key**: value`.
- **Trích xuất fact, xử lý correction và lọc nhiễu (`extract_profile_updates` trong `lab/src/memory_store.py`)**:
  - Tách câu bằng `split_sentences`, bỏ qua câu hỏi (`_QUESTION_HINT_RE`).
  - Lọc các mệnh đề phủ định hoặc nhiễu (`_NOISE_OR_NEGATION_RE`: `"không còn"`, `"chỉ là câu đùa"`, `"mình đùa"`, `"chỉ là nơi"`, `"đi họp"`, `"thông tin cũ"`, `"ví dụ cũ"`, ...).
  - Với nơi ở (`_extract_location_from_sentence`), ưu tiên mẫu chuyển đổi `"từ <cũ> sang <mới>"` hoặc mệnh đề khẳng định nơi ở sau khi bỏ các mệnh đề phủ định; với nghề nghiệp (`_extract_profession_from_sentence`), yêu cầu từ khóa vai trò cho mẫu `"làm <nghề>"` và bỏ qua cụm bắt đầu bằng `"ở"`, `"sống"`, `"việc"` để không nhầm nơi ở hay động từ thường thành nghề nghiệp.
  - Khi user đính chính (ví dụ từ Đà Nẵng sang Huế, hoặc backend engineer sang MLOps engineer), `upsert_facts` ghi đè field tương ứng bằng giá trị mới; riêng `interests` và `response_style` được gộp không trùng lặp.
- **Compact memory (`CompactMemoryManager` & `summarize_messages` trong `lab/src/memory_store.py`)**:
  - Mỗi `thread_id` có state độc lập (`messages`, `summary`, `compactions`, `pinned_facts`).
  - Khi `len(messages) > keep_messages` và tổng token (`summary` + `messages`) vượt `threshold_tokens`, phần tin nhắn cũ (`messages[:-keep_messages]`) được tách ra để cập nhật `pinned_facts` (bảo toàn fact ổn định qua nhiều lần nén) và ghép thành `summary` ngắn gọn (giới hạn số dòng lịch sử gần nhất để summary không phình to), giữ nguyên `keep_messages` tin nhắn gần nhất và tăng `compactions` lên 1.
- **Hai Agent (`BaselineAgent` trong `lab/src/agent_baseline.py` và `AdvancedAgent` trong `lab/src/agent_advanced.py`)**:
  - `BaselineAgent` chỉ lưu `SessionState` theo `thread_id` trên RAM, không tạo `User.md`, `compaction_count` và `memory_file_size` luôn trả `0`.
  - `AdvancedAgent` kết hợp đủ 3 lớp: (1) recent messages trong `CompactMemoryManager`, (2) `UserProfileStore` đọc/ghi bền vững xuống `User.md`, (3) compact summary khi thread dài. `_estimate_prompt_context_tokens` cộng `User.md` + `summary` + `recent messages`.

## Hai bảng benchmark CP4

Kết quả chạy thật từ `lab/results/benchmark.txt`:

### Standard Benchmark (`conversations.json`)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2915 | 13172 | 0.0000 | 0.00 | 0 | 0 |
| Advanced | 3127 | 23008 | 1.0000 | 5.00 | 444 | 0 |

### Long-Context Stress Benchmark (`advanced_long_context.json`)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2758 | 22723 | 0.0000 | 0.00 | 0 | 0 |
| Advanced | 2840 | 9089 | 1.0000 | 5.00 | 228 | 17 |

- **Công thức `heuristic_quality` (`0–5`) và giới hạn**:
  - Trong `lab/src/benchmark.py`, `heuristic_quality(answer, expected)` tính: `3.5 * recall_points(answer, expected) + 0.75` (nếu không phải câu trả lời `"chưa có thông tin"` / `"không biết"`) `+ 0.5` (nếu độ dài >= 12 ký tự) `+ 0.25` (nếu độ dài <= 320 ký tự), kẹp trong `[0.0, 5.0]`.
  - Giới hạn: đây là heuristic kiểm tra sự hiện diện của từ khóa kỳ vọng và độ gọn của chuỗi ở chế độ offline, không đánh giá được độ tự nhiên ngữ nghĩa hay khả năng suy luận của LLM thật.
- **Chuẩn hóa recall và phạm vi phép đo**:
  - `recall_points` chuẩn hóa Unicode NFC và `casefold()` trước khi kiểm tra từng chuỗi trong `expected_contains` (đủ = `1.0`, một phần = `0.5`, không có = `0.0`, `expected` rỗng = `0.0`).
  - `Agent tokens only` cộng `estimate_tokens(user) + estimate_tokens(assistant)` trên mọi lượt (cả training thread và recall thread). `Prompt tokens processed` cộng toàn bộ context nạp vào từng lượt (Baseline: lịch sử thread hiện tại; Advanced: `User.md` + `summary` + `recent messages`).
  - Mỗi suite chạy trong `tempfile.TemporaryDirectory()` riêng qua `dataclasses.replace(config, state_dir=...)` nên state luôn sạch trước khi chạy và tự dọn sau khi xong. Chạy lại `python lab/src/benchmark.py` lần thứ hai cho kết quả giống hệt lần đầu ở cả 6 chỉ số trên cả 2 bảng.

## Phân tích và test CP5

- **Recall qua instance mới**: `AdvancedAgent` ghi fact ổn định ra đĩa tại `state/profiles/<user>/User.md`, nên khi khởi tạo instance `AdvancedAgent` mới hoặc hỏi ở thread recall mới hoàn toàn, agent vẫn đọc lại được hồ sơ và đạt `1.0000` recall trên cả hai bộ dữ liệu (trong khi `BaselineAgent` đạt `0.0000`).
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)**: Ở `conversations.json`, mỗi conversation chỉ có 10 lượt ngắn (~300–400 token/thread, dưới ngưỡng `compact_threshold_tokens = 600`), nên compaction chưa kích hoạt (`Compactions = 0`). Trong khi đó, `AdvancedAgent` phải nạp thêm `User.md` (tăng dần tới 444 bytes) vào prompt ở mọi lượt training và recall, làm `Prompt tokens processed` tăng từ `13,172` (Baseline) lên `23,008` (Advanced).
- **Tác dụng của compact ở thread dài (Stress)**: Ở `advanced_long_context.json` (16 lượt rất dài), `BaselineAgent` tích lũy toàn bộ lịch sử tăng tuyến tính theo số lượt (`22,723` prompt tokens), còn `AdvancedAgent` kích hoạt `17` lần compact, giữ lại `4` tin nhắn gần nhất và tóm tắt phần cũ, giảm `Prompt tokens processed` xuống còn `9,089` (giảm ~60%) mà vẫn đạt `1.0000` cross-session recall.
- **Rủi ro bộ nhớ và giới hạn so khớp chuỗi**:
  - `Memory growth`: Standard tăng `444` bytes, Stress tăng `228` bytes; nếu tích lũy quá nhiều fact vụn vặt theo thời gian, `User.md` sẽ làm tăng chi phí prompt cố định ở mọi phiên mới.
  - Nếu extractor bắt nhầm nhiễu hoặc câu đùa, fact sai sẽ nằm dai dẳng trong `User.md` cho tới khi được đính chính; ngược lại, khi nén nhiều lần, `summary` có thể làm rơi các chi tiết dài hạn nếu không được đưa vào `pinned_facts` hoặc `User.md`.
  - Chế độ offline dựa trên regex/từ khóa và so khớp chuỗi con NFC+casefold, nên nhạy với cách diễn đạt mới chưa lường trước hoặc các câu hỏi gián tiếp không chứa từ khóa nhận diện.
- **Test cá nhân (`lab/tests/student/test_agents.py`) và log kiểm chứng**:
  - Hoàn thiện 4 test bắt buộc (`test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`) và bổ sung 1 test ngoài dataset (`test_correction_noise_and_short_thread_overhead`) kiểm tra đính chính địa điểm Hải Phòng -> Đà Lạt, bỏ qua nhiễu Singapore / câu đùa làm CEO, và kiểm chứng chi phí prompt ở thread ngắn.
  - Log chạy thật: `lab/results/pytest-core.txt` (`27 passed`), `lab/results/pytest-student.txt` (`5 passed`), `lab/results/benchmark.txt`, và `python lab/tools/test_lab.py -q` (`52 passed`).
- **Lỗi đã phát hiện và khắc phục**:
  - Khi kiểm tra `extract_profile_updates` trên câu đính chính `"giờ mình đang ở Huế chứ không còn ở Đà Nẵng mỗi ngày nữa"`, `_CLAUSE_SPLIT_RE` ban đầu tách cả từ `còn`, vô tình cắt `"không còn ở Đà Nẵng"` thành `"không"` và `"ở Đà Nẵng"`, làm fact cũ ghi đè lại fact mới. Ngoài ra, câu `"chuyển sang ở Đà Lạt"` trong test ngoài dataset từng bị regex nghề nghiệp bắt nhầm thành `"ở Đà Lạt"`.
  - Khắc phục: bỏ `còn` khỏi `_CLAUSE_SPLIT_RE`, thêm `"ở"`, `"sống"` vào `_PROFESSION_SKIP_PREFIXES` và kiểm tra `find_known_locations(candidate)` trong `_extract_profession_from_sentence`. Sau khi sửa, toàn bộ `52/52` test và cả hai bảng benchmark đều đạt `1.0000` recall.

## Bonus và tự đánh giá

- Phần bonus (B1–B3): Không thực hiện. Tập trung hoàn thiện đầy đủ và kiểm chứng kỹ phần bắt buộc chạy offline.
- Tự đánh giá phần bắt buộc (C1–C10): **100/100** (đủ code 4 module, 5 test cá nhân có assertion thật, log chạy thật tái hiện được, báo cáo đầy đủ số liệu và phân tích).
- Tự đánh giá bonus (B1–B3): **0/10**.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ**: Sử dụng trợ lý AI lập trình để rà soát yêu cầu đề bài, hỗ trợ viết scaffold cho 4 module (`memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`), viết test cá nhân và chạy kiểm tra lại toàn bộ kết quả trên môi trường thật.
- **Tài liệu tham khảo**: Tài liệu nội bộ của repo (`docs/contracts.md`, `docs/RULES.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, `lab/src/vi_text.py`).
- **Khó khăn và cách kiểm chứng**: Khó khăn chính là xử lý tiếng Việt tự nhiên khi vừa có đính chính vừa có mệnh đề nhiễu/câu đùa trong cùng một câu hoặc xuyên nhiều phiên. Cách tự kiểm chứng là chạy trực tiếp autograder, viết thêm ca kiểm thử ngoài dataset trong `test_agents.py`, và kiểm tra từng câu recall chưa đạt 1.0 trước khi chốt kết quả.
