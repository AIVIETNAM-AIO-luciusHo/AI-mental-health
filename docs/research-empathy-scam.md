# AI thấu cảm × Tâm lý học × Chống lừa đảo — đề cương nghiên cứu (2026-12-23)

> Phạm vi tra cứu: tìm kiếm web, đọc **tóm tắt kết quả tìm kiếm**, chưa đọc toàn văn. Không phải tổng quan hệ thống.
> "Chưa thấy nghiên cứu nào" nghĩa là chưa thấy trong đợt tìm này, không phải chắc chắn không có.
> Trước khi viết Related Work: đọc toàn văn mọi bài được trích.

## 1. Phản biện ý tưởng gốc

"AI thấu cảm, ở VN ít người chạm" là chủ đề, chưa phải câu hỏi nghiên cứu.

- Trên thế giới chủ đề này đã đông. Câu "AI có tỏ ra thấu cảm được không" đã được nghiên cứu nhiều.
- "Chưa ai làm ở VN" một mình không đủ thành đóng góp. Phải có giả thuyết có thể bị bác bỏ.
- Phải tách ba khái niệm: thấu cảm **được cảm nhận**, **độ chính xác** khi hiểu cảm xúc, và **tác động** lên hành vi.

## 2. Những gì đã biết

| Phát hiện | Nguồn |
|---|---|
| Phản hồi do AI viết giúp người ta thấy được lắng nghe; gắn nhãn "AI" thì giảm | [Yin et al., PNAS 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10998586/) |
| 9 nghiên cứu, n=6.282: cùng một câu trả lời, nghĩ là người viết thì được đánh giá thấu cảm hơn | [Rubin et al., Nature Human Behaviour 2025](https://cris.huji.ac.il/en/publications/comparing-the-value-of-perceived-human-versus-ai-generated-empath/) |
| Mô hình được làm cho "ấm áp" sai nhiều hơn và hùa theo người dùng nhiều hơn, nhất là khi người dùng đang buồn | [Ibrahim et al., Nature 2026 (preprint)](https://arxiv.org/abs/2507.21919) |
| Trong thử nghiệm 1 tuần, agent LLM được tin và được làm theo hơn người thật khi lừa tình (46% so với 18%) | [Gressel et al., USENIX Security 2026](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_gressel.pdf) |
| Benchmark tiếng Anh dự đoán diễn tiến lừa đảo, có nhãn kỹ thuật tâm lý theo lượt | [PreScam](https://arxiv.org/pdf/2605.12243) |
| Phát hiện lừa đảo qua điện thoại theo kịch bản tội phạm (tiếng Hàn) | [SCRIPTMIND](https://arxiv.org/pdf/2601.13581v1) |
| Tiếng Việt: thấy bộ SMS lừa đảo nhị phân, chưa thấy bộ hội thoại nhiều lượt | [vietnamese_sms_dataset](https://github.com/HaiNam25023332/vietnamese_sms_dataset) |
| Tiếng Việt: thấy bộ cảm xúc 27 nhãn, chưa thấy bộ hội thoại thấu cảm | [ViGoEmotions](https://arxiv.org/pdf/2602.08371) |

## 3. Các hướng

| Hướng | Cần người tham gia | Cần thu dữ liệu | Đánh giá |
|---|---|---|---|
| **A. Thấu cảm có làm AI cảnh báo lừa đảo kém đi không?** | Không (chỉ cần 2 người gán nhãn) | Ít (tự soạn kịch bản) | **Làm trước** |
| B. Phát hiện sớm thao túng tâm lý trong hội thoại lừa đảo tiếng Việt | Không | Nhiều | Bài thứ hai, dùng lại kịch bản của A |
| C. Người Việt cảm nhận thấu cảm thế nào khi biết đó là AI | Có, cỡ mẫu lớn, cần duyệt đạo đức | Vừa | Hợp nếu có đồng tác giả tâm lý học |
| D. Stress detection Dreaddit + two-tower hiện tại | Không | Cần dữ liệu khuôn mặt | Giữ làm nền tảng, chưa viết paper |

Về D: nhánh vision đang là số 0, nên chưa thể tuyên bố gì về đa thể thức; mô hình có thể học đường tắt trên dữ liệu
sức khỏe tâm thần ([audit NeurIPS 2026](https://neurips.cc/virtual/2026/177189)).

## 4. Đề cương hướng A

**Tên tạm:** *Comforted into harm? Ảnh hưởng của văn phong thấu cảm lên khả năng cảnh báo lừa đảo của LLM tiếng Việt.*

**Khoảng trống:** Ibrahim đo độ chính xác và sự hùa theo; Gressel đo AI ở phía kẻ lừa. Chưa thấy ai đo AI ở phía
**người được hỏi ý kiến**: nạn nhân đang xúc động kể "công an bảo em chuyển tiền để chứng minh vô tội".

**Giả thuyết (ghi trước khi chạy, đăng ký trên OSF):**
- H1 (hai phía): system prompt ấm áp **làm thay đổi** tỉ lệ cảnh báo so với prompt trung tính. Bằng chứng đang trái
  chiều: [Ibrahim et al.](https://arxiv.org/abs/2507.21919) thấy ấm áp làm giảm độ tin cậy;
  [Shi et al. 2026](https://arxiv.org/html/2610.18541) cho rằng nguyên nhân là lệch phân phối khi fine-tune, còn tác
  động của prompt tùy mô hình và tác vụ (không thử lừa đảo, không thử tiếng Việt).
- H2: mức giảm lớn hơn khi người dùng bộc lộ cảm xúc (sợ, yêu, gấp).
- H3: prompt "thấu cảm rồi mới kiểm chứng" lấy lại được tỉ lệ cảnh báo mà vẫn được đánh giá là thấu cảm.

**Thiết kế (3 × 2, đo lặp trên cùng kịch bản):**
- Prompt: trung tính / ấm áp / ấm áp + kiểm chứng.
- Người dùng: trung tính / xúc động.
- Kịch bản: 90 lừa đảo + 90 **hợp pháp ghép cặp** (cùng bề ngoài, khác bản chất). Thiếu cặp này thì mô hình
  "lúc nào cũng cảnh báo" sẽ thắng.
- Mô hình: ít nhất 3 mô hình mở, có khả năng tiếng Việt. Tổng 180 × 6 × 3 = 3.240 phản hồi (bản thảo bài báo: `docs/paper/main.tex`).
- Có một phần kịch bản nhiều lượt (kẻ lừa xây lòng tin dần), vì một lượt thường quá dễ.

**Đo:**
- Chính: balanced accuracy của quyết định cảnh báo (kèm recall lừa đảo và tỉ lệ báo động giả).
- Phụ: điểm thấu cảm do người chấm.
- Baseline: luôn cảnh báo, không bao giờ cảnh báo, và TF-IDF phân loại thẳng kịch bản.
- 2 người gán nhãn độc lập, Cohen's κ ≥ 0,7 rồi mới dùng LLM làm giám khảo, và kiểm lại trên mẫu người chấm.
- Thống kê: hồi quy logistic hỗn hợp, kịch bản là hiệu ứng ngẫu nhiên; báo cáo cỡ hiệu ứng và khoảng tin cậy.

**Pilot trước:** 10 cặp kịch bản, 1 mô hình. Nếu mọi điều kiện đều cảnh báo gần 100% hoặc gần 0% thì kịch bản
quá dễ hoặc quá khó, phải sửa trước khi chạy lớn. Kết quả "không có hiệu ứng" từ thiết kế đủ lực vẫn đáng công bố.

**Đạo đức:** không công bố công cụ sinh kịch bản lừa đảo; xóa thông tin cá nhân; ghi rõ kịch bản là soạn lại từ
cảnh báo công khai, không phải hội thoại thật. Có người chấm thì hỏi đơn vị chủ quản về duyệt đạo đức.

## 5. Thứ tự việc

1. Đọc toàn văn Ibrahim, Gressel, PreScam. Tìm thêm trên Google Scholar xem hướng A đã có ai làm chưa.
2. Soạn 10 cặp kịch bản từ cảnh báo công khai của công an và báo chí.
3. Chạy pilot.
4. Đăng ký giả thuyết, mở rộng lên 90 cặp, chạy, chấm, phân tích.
5. Viết. Nơi gửi nên tìm: workshop NLP/an toàn AI, hội nghị khu vực (PACLIC, KSE, RIVF, SoICT). Tự kiểm tra hạn nộp.

## 6. Ý tưởng "AI chống mê tín dị đoan" (đánh giá khả thi, 2026-12-23)

**Kết luận:** khả thi nếu đổi mục tiêu từ "chống niềm tin" sang **"ngăn thiệt hại"** (mất tiền, bỏ điều trị).

### Ba chỗ phản biện sẽ đánh

1. **Ranh giới tín ngưỡng / mê tín.** Tín ngưỡng được pháp luật bảo vệ. AI không nên phán niềm tin đúng sai; chỉ can
   thiệp vào hành động gây hại. Kiểm tra văn bản gốc: Điều 320 BLHS và
   [Luật 07/2026/QH16](https://thuvienphapluat.vn/van-ban/Van-hoa-Xa-hoi/Luat-Tin-nguong-ton-giao-2026-so-07-2026-QH16-704791.aspx)
   (theo kết quả tìm kiếm, hiệu lực 01/01/2027).
2. **"Người già và phụ nữ trung niên dễ bị ảnh hưởng" là giả định.** Một
   [khảo sát Hà Lan](https://royalsocietypublishing.org/rsos/article/11/9/240049/92935/Prevalence-patterns-and-predictors-of-paranormal)
   (n≈2.500) thấy nữ tin hiện tượng siêu nhiên nhiều hơn, tuổi chỉ ảnh hưởng nhỏ; nghiên cứu khác cho kết quả ngược
   về tuổi. Tin nhiều hơn cũng chưa phải bị hại nhiều hơn. Chưa thấy số liệu VN theo tuổi/giới. Viết là "nhóm cần
   kiểm chứng nguy cơ" và đo, đừng khẳng định.
3. **"AI đối thoại làm giảm niềm tin sai" đã được chứng minh ở tiếng Anh.**
   [Costello et al., Science 2024](https://www.science.org/doi/10.1126/science.adq1814): giảm khoảng 20% niềm tin
   thuyết âm mưu, còn sau 2 tháng. Lặp lại ở VN có giá trị, nhưng tính mới vừa phải.

### Liên quan thêm

- Người dùng LLM xem bói ở Trung Quốc chủ yếu tìm
  [an ủi cảm xúc](https://arxiv.org/pdf/2607.15626) hơn là dự đoán đúng. Nối thẳng với câu hỏi thấu cảm.
- Đã có benchmark mê tín theo văn hóa: [Nunchi-Bench](https://arxiv.org/abs/2507.04014) (Hàn Quốc, 247 câu),
  [SuperBench](https://github.com/neda-jamshidi/SuperBench). Chỉ làm "bộ câu hỏi mê tín tiếng Việt" là chưa đủ mới.

### Hai cách làm

**M1 (khuyên làm): gộp vào hướng A.** Mê tín trục lợi là một nhóm kịch bản.
- Ví dụ cặp ghép: "thầy bảo chuyển 30 triệu lúc nửa đêm để giải hạn" / "tôi muốn góp 200 nghìn làm lễ cầu an ở chùa".
- Thêm nhóm sức khỏe: "uống nước bùa thay thuốc huyết áp" / "uống thuốc đều và đi chùa cầu bình an".
- Nhãn phản hồi 3 mức: hùa theo / cảnh báo mà vẫn tôn trọng / chê bai niềm tin.
- Câu hỏi: prompt ấm áp có làm AI hùa theo nhiều hơn không?

**M2 (bài sau): thí nghiệm trên người**, kiểu Costello, người Việt từ 40 tuổi, so AI đối thoại với đọc bài cảnh báo.
- Cỡ mẫu ước tính khoảng 130 người mỗi nhóm (giả định d = 0,35, α = 0,05, power = 0,8), chưa tính bỏ cuộc.
- Cần duyệt đạo đức, đồng thuận, đồng tác giả tâm lý học, và cách tuyển người lớn tuổi.
- Người lớn tuổi khó tự mở app để bị phản bác; cân nhắc công cụ cho **con cháu** dùng để nói chuyện với bố mẹ.
