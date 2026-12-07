# LAB 21 · Báo cáo (1 trang)

Nhóm: Nguyễn Thảo Quyên (bài cá nhân, 2A202603895) · Máy: Colab T4 (Tesla T4, fp16) · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-NguyenThaoQuyen-2A202603895-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF (Google Drive, thư mục gồm adapter LoRA và 3 file GGUF f16 / Q8_0 / Q4_K_M): https://drive.google.com/drive/folders/1X2ByCouqOOHy__kQZEgMdBvlx__WC0E1 · Công cụ AI đã dùng: Claude Code (đọc repo, điền số liệu vào báo cáo)

## 1 · Mask audit
Mỗi quyết định của trợ lý là một dòng train; chỉ phần model viết ở lượt cuối (khối `<tool_call>…</tool_call><|im_end|>`) mang loss: 37 / 1194 token (3.1%) ở task A-0002, quyết định 3/4. System prompt, câu người dùng và tool result nằm trong phần context, không mang loss, vì tool result là lời của thế giới chứ không phải của model. Ở mode `everything` thì 1194 / 1194 token mang loss, kể cả tool result (`tool results supervised = True`), nên model sẽ học cách tự viết observation. Prompt lúc inference là prefix của text train (`True`), còn nếu render cả trajectory một lần thì chỉ 1/4 lượt có prefix đúng, vì thế phải tách mỗi quyết định một dòng.

## 2 · Train
Config: r=16, α=32, target modules = all-linear, lr = 2e-4, 1 epoch (130 bước, effective batch 8) · rows: 1040 · thời gian: 11.5 phút.
Loss giảm từ 0.645 (bước 5) xuống 0.004 (bước 130); chỉ 3.1% token (34,400 / 1,118,648) mang loss và 10,092,544 tham số được train (1.67%). Loss thấp chỉ cho biết model khớp các token được supervise trên tập train, chưa cho biết model làm đúng task trên dev, nên kết luận chờ bước 3. Log có cảnh báo CUDA OOM (allocator retry) ở vài bước đầu; train vẫn chạy hết.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3, 60 dev task LogiX mỗi contract)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.27 | 13,283 |
| adapted | zero | 1.00 | 3,396 |
| regression: contract còn lại (SQL, prompt few cho cả hai) | base → adapted | 0.17 → 0.32 | |

Kết luận: trên contract tool, adapter thắng prompt mạnh nhất của base: pass^k 1.00 so với 0.27 (base zero chỉ 0.07), và tốn 3,396 token cho mỗi task giải được so với 13,283, tức ít hơn khoảng 3.9 lần (prompt/call 1056 so với 1920). Trên SQL, contract không được train, điểm không giảm mà tăng từ 0.17 lên 0.32 (pass^1 0.28 → 0.39, format 0.68 → 0.96); tôi chưa giải thích chắc chắn được vì sao. Cái phải trả là công train 11.5 phút trên T4, và một adapter phải bảo trì riêng.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF, adapter, 60 task ở §3; 10 task GGUF là 10 task đầu trong đó) | — | 1.00 |
| n21-f16.gguf | 1198.2 | 1.00 |
| n21-Q8_0.gguf | 639.4 | 1.00 |
| n21-Q4_K_M.gguf | 396.7 | 1.00 |

Trên 10 task dev đầu tiên (k = 3, cùng task ID với HF, `same_task_ids = true`), cả ba file GGUF đều giữ pass^k 1.00 và format 1.00, nên export và lượng tử hoá xuống Q4_K_M (nhỏ hơn f16 khoảng 3 lần) không làm mất điểm nào mà chúng tôi đo được. Chat template nằm trong GGUF (4168 ký tự, `template_in_gguf = true`) và llama-server chạy với `--jinja`, nên không cần chép template thủ công. Vì chỉ chấm 10 task, kết luận này yếu hơn so với 60 task ở §3 (xem §5).

## 5 · Điều chúng tôi chưa chắc
- **Số task và k nhỏ.** §3 dùng 60 task dev và k = 3, chỉ một seed (nhiệt độ 0.7). Với k = 3 thì pass^k = 1.00 chỉ nói rằng 3 lần thử đều qua, chưa chứng minh model luôn đúng. Phần export (§4) chỉ chạy 10 task trong 60 task đó, nên 1.00 ở đó có khoảng sai số lớn hơn nhiều.
- **Dev và train cùng một nguồn.** Task dev lấy từ cùng các mẫu tác vụ với dữ liệu train, nên 1.00 gần như là trần của kiểu task này. Số này không nói gì về task ngoài các mẫu đó.
- **Baseline bị giới hạn bởi model nhỏ.** Qwen3-0.6B với prompt few-shot chỉ đạt 0.27 (zero-shot 0.07). Khoảng cách 0.27 → 1.00 phản ánh cả giới hạn của model 0.6B với prompt, không chỉ giá trị của LoRA.
- **SQL tăng chưa giải thích được.** Contract SQL không được train nhưng điểm tăng 0.17 → 0.32; chúng tôi chưa kiểm tra nguyên nhân (có thể do định dạng đầu ra tốt hơn, 0.68 → 0.96).
- **Khác biệt chạy.** Bước 3 phải chạy với `--batch 4` vì batch mặc định bị hết bộ nhớ trên T4, và seed lấy mẫu phụ thuộc cách chia batch, nên số có thể lệch nhẹ nếu chạy lại. Log train có cảnh báo CUDA OOM (allocator retry) nhưng train vẫn xong. Phần HF chạy trên GPU T4, phần GGUF chạy llama-server trên CPU (bản build có CUDA mất quá lâu trên Colab), nên thời gian chạy hai phần không so sánh được.
- **Một run duy nhất.** Chưa có lặp lại để biết độ dao động giữa các lần train.
