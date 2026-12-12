# Tổng kết Nhánh Nghiên cứu Vật lý + Machine Learning (R038 – R056)

Tài liệu này tổng hợp đầy đủ, trung thực và có thể kiểm chứng lại toàn bộ các vòng nghiên cứu của nhánh **Physics + ML-Hybrid** (`exp/038` đến `exp/056`) cho cuộc thi **NeurIPS 2026 Smart Buildings** (`competition_id: 157303`), phục vụ việc hợp nhất báo cáo chung theo chuẩn **NeurIPS 2026** (`Formatting_Instructions_For_NeurIPS_2026`).

---

## 1. Động cơ nghiên cứu & Lý do chọn hướng Physics + ML nhẹ (GBDT)

1. **Giới hạn của nền vật lý thuần (`B0 0.00953` → `FlowMatched 0.00952` → `Responsive 0.00939`):**
   - Bộ giải vật lý cân bằng nhiệt + lưới tìm kiếm **680 điểm** (`17 áp suất × 10 nhiệt độ gió cấp × 4 tỷ lệ gió hồi`) cộng thêm điểm economizer đã rất mạnh ở bài toán tối ưu thiết bị khi biết tải nhiệt từng phòng.
   - Tuy nhiên, cảm biến tòa nhà **chỉ cung cấp tổng số người toàn tòa (`num_occupants`)**, không cho biết cụ thể phòng nào đang trống. Quy tắc 1 bước của `Responsive` chỉ gán được các lượt rời đi cực kỳ rõ nét, bỏ sót rất nhiều phòng đã trống từ đầu/giữa chiều, khiến HVAC tiếp tục sưởi/làm mát cho phòng trống suốt nhiều giờ.
2. **Vì sao không dùng RL thuần hay Neural Network nặng:**
   - Số vùng thay đổi theo từng tòa nhà (`39`–`85` vùng), chi phí mô phỏng dài (`8.640` bước/episode), rất khó khái quát zero-shot sang tòa nhà ẩn trên Kaggle và phải chạy offline CPU trong giới hạn 9 giờ.
3. **Chiến lược Hybrid Physics + GBDT (`max_depth = 3`):**
   - **Giữ nguyên 100%** xương sống vật lý + lưới cơ sở 680 điểm + tính nhân quả nghiêm ngặt.
   - **Chỉ đặt ML vào đúng bài toán suy luận trạng thái ẩn:** (a) khử nhiễu dư nhiệt (`Thermal Residual Denoiser`, `GradientBoostingRegressor`, 50 cây, 15 đặc trưng gồm đồ thị tường kề `zone_map`) và (b) phân loại phòng có người vừa rời đi (`GradientBoostingClassifier`, 80–100 cây, 43–61 đặc trưng, chỉ xếp hạng tập phòng còn người `eligible-only`).
   - **Chống rò rỉ dữ liệu tuyệt đối:** chỉ thu dữ liệu on-policy và kiểm định **Nested Leave-One-Building-Out (LOBO)** trên đúng **4 tòa development (`building_train_1, _2, _4, _5`)**, tuyệt đối không đọc/train/tune trên 2 tòa `confirmation` (`building_train_7, _8`).
   - **Triển khai thuần NumPy vector hóa:** trích xuất cây sang JSON nén `zlib+base64` (~30 KB), suy luận khớp bit-exact (`< 1e-12`) với `sklearn` và chạy nhanh hơn cả B0 lẫn Responsive trên CPU.

---

## 2. Bảng tiến hóa tổng thể (Tách biệt rõ Local Proxy vs Kaggle Public LB & 3 thành phần reward)

### 2.1. Tập Development (4 ca đại diện 4 khí hậu × 8.640 bước = 30 ngày) & Kaggle Public LB

| Phiên bản | Nhánh / Policy Class | Policy SHA-256 (8 ký tự đầu) | Local Proxy (4 ca dev) | vs B0 (Local) | `Prod` (4 ca) | `Energy` (4 ca) | `Carbon` (4 ca) | Runtime 4 ca | Kaggle Public LB (`team_reported`) | vs B0 (LB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0** | `HeatBalanceDispatchPolicy` | `43c20dde` | 0.015965 | 0,00% | -10.8174 | 1125.89 | 1600.35 | 5.315,6 s | `0.00953` | 0,00% |
| **Responsive** | `ResponsiveDispatchPolicy` | `d99a4732` | 0.015769 | +1,23% | -14.8030 | 1108.79 | 1571.67 | 3.793,9 s | `0.00939` | +1,47% |
| **R051** | `ResponsiveMLTwoStagePolicy` (`exp/051`) | `a21a1f4e` | 0.015699 | +1,67% | -17.9809 | 1095.98 | 1562.78 | — | `0.00931` | +2,31% |
| **R053 (Best ML LB)** | `ResponsiveMLArcticShieldPolicy` (`exp/053`) | `805df1af` | 0.015548 | +2,61% | -11.5795 | 1092.17 | 1559.83 | 5.423,4 s | **`0.00922`** | **+3,25%** |
| **R054** | `ResponsiveMLLongHorizonPolicy` (`exp/054`) | `54400fb4` | 0.015465 | +3,13% | -9.7555 | 1090.42 | 1552.70 | 3.470,4 s | `0.00926` | +2,83% |
| **R055** | `ResponsiveMLFrozenDenoisedPolicy` (`exp/055`) | `fb93d315` | 0.015430 | +3,35% | -7.9651 | 1090.13 | 1552.33 | 3.160,5 s | *(chưa nộp)* | — |
| **R056 (Best Local)** | `ResponsiveMLArcticDenoisedPolicy` (`exp/056`) | `6dde9bef` | **0.015428** | **+3,36%** | **-4.5955** | 1092.37 | 1559.81 | **3.503,7 s** | `0.00925` | +2,94% |

- **Tập Confirmation giữ riêng 10 ca (`building_train_7`/`_8`, 8.640 bước, R054 vs B0 — `round-054-ml-longhorizon-shield/colab-confirm-verified.json`):**
  - B0 `0.006987` → R054 **`0.006738`** (**`+3,559%` vs B0, 10/10 thắng, `worst_scenario_regression = 0,0%`**, `Energy -66.84`, `Carbon -75.33`, `Prod -13.54` vs B0 `-1.96`).

### 2.2. Chi tiết 4 ca Development 8.640 bước (Local Proxy)

| Scenario (8.640 bước) | B0 | Responsive | R051 | R053 | R054 | R055 | R056 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.042412 | 0.041965 | 0.042022 | 0.041522 | 0.041207 | 0.041049 | **0.041029** |
| `building_train_1/phoenix_5` | 0.014113 | 0.014035 | 0.013773 | 0.013764 | 0.013764 | **0.013712** | 0.013737 |
| `building_train_4/denver_2` | 0.004636 | 0.004476 | 0.004452 | 0.004359 | **0.004348** | 0.004412 | 0.004397 |
| `building_train_1/atlanta_2` | 0.002697 | 0.002600 | 0.002546 | 0.002549 | **0.002542** | 0.002548 | 0.002549 |

---

## 3. Các cải tiến kỹ thuật cốt lõi theo từng chặng

1. **R039 – R040 (`exp/039`, `exp/040`):** Đặt nền móng GBDT nhân quả có chặn vật lý (`0.55 <= persist2 <= 1.65`, `zone_noise_person <= 0.65`, `spread0 <= 0.40`, bảo toàn tổng số người), kết hợp quản lý bồn boiler (`precharge`, `pump_boost 350 K`, xả `17:30`, `310 K` trời ấm), cắt cuối ngày `18:55`, đệm rạng sáng trời nóng và hạ áp R032.
2. **R051 (`exp/051`, Kaggle LB `0.00931`):** Nâng lên GBDT 2 tầng ban ngày (`t0+1` 25 đặc trưng + `t0+2` 38 đặc trưng), warm-start `sig` Ngày 1, tách biên nhả lạnh `6.0 K` riêng cho tập Responsive 0-FP vs `3.0 K` cho ML, hoãn sưởi bảo thủ cho vùng ấm buổi sáng. Giảm `-0.00008` trên LB so với Responsive (`0.00939 → 0.00931`).
3. **R052 (`exp/052`):** Đưa **đồ thị mặt bằng `zone_map`** vào hệ 3 mô hình GBDT: Thermal Denoiser 15 đặc trưng (giảm LOBO MAE **64,2%–72,1%**), xếp hạng `eligible-only` giảm 40% FP, và bộ điều khiển `lead_scale` sáng kinh tế theo phân vị p95 cho ngày lạnh/mát (`< 285 K`).
4. **R053 (`exp/053`, Kaggle LB `0.00922` — cao nhất nhánh ML):** Giải quyết triệt để rò rỉ tiện nghi Ngày 6–30 bằng 3 lớp bảo vệ tổng quát: (a) giữ `3.0 K` tại `t0` cho Responsive và chỉ mở khóa `6.0 K` sau khi `t0+1` xác nhận bền + thu hồi xung nảy ngược (`resp_revocations`); (b) co biên lạnh theo quy luật khuếch đại phạt `1/count_now` khi `count <= 6`; (c) phục hồi khối nhiệt `mass` sau cuối tuần Bắc Cực (`<= 8.0 h` khi `mass_gap_med > 5.0` hoặc `mass_gap_max > 6.5`). Giảm thêm `-0.00009` trên LB (`0.00931 → 0.00922`, **`+3,25%` vs B0**).
5. **R055 – R056 (`exp/055`, `exp/056`):** Phát hiện và sửa **lỗi tự triệt tiêu `prev_innov`** (đóng băng `prev_innov` ở `t0-1` khi khử nhiễu `t0+1`/`t0+2`), đưa Nested LOBO recall Tầng 1 từ **`85,25% → 96,07%`** (`Precision 99,56%`, near-band FP giảm **7,4×** xuống `0,17%`); vector hóa suy luận GBDT (`< 1e-12`, nhanh hơn R053 35%); thêm thu hồi nảy ngược ML ở `t0+2`, trần `lead_scale <= 1.60` ngày nóng, và bỏ Stage-2 không có kiểm chứng `t0+3` trong R056 (đưa `Prod` 4 ca dev xuống kỷ lục **`-4.60`**, giảm 60,3% so với R053 `-11.58`, `0` contradictions).

---

## 4. Các giả thuyết KHÔNG đúng như dự định & Bài học khoa học (Cực quan trọng cho Report)

1. **R054 (`0.00926` LB) tụt `+0.00004` so với R053 (`0.00922` LB) dù thắng `+0,53%` trên 4 ca dev:**
   - *Nguyên nhân:* `fairbanks_1` chiếm 66% trọng số của dev 4 ca; ngưỡng cứng `daily_outside < 245.5 K (-27,6°C)` quá khớp vào ngày lễ MLK (`16/01/2023`, trống người) của `fairbanks_1`, đồng thời tắt `boiler_precharge/pump_boost 350 K` ở khí hậu mát `0°C–12°C` làm tăng mạnh phạt tiện nghi trên tòa nhà chưa từng thấy (thể hiện ngay trong `confirmation` R054: `fairbanks_8 dProd = -3.52`, `atlanta_8 dProd = -2.07`, và hồi đó thiếu đối chứng tay đôi R054 vs R053 trên `confirmation`).
2. **R056 (`0.00925` LB) tốt hơn R054 (`0.00926`) nhưng vẫn sau R053 (`0.00922`) `+0.00003` dù thắng R053 `+0,77%` cục bộ:**
   - *Nguyên nhân:* R056 loại bỏ hoàn toàn quá khớp của R054 và cắt 60,3% phạt tiện nghi trên dev (`-11.58 → -4.60`), nhưng việc siết khiên kép gốc+khử nhiễu trên **mọi khí hậu** + bỏ Stage-2 + co biên `count <= 10` làm giảm một phần sản lượng cắt tải năng lượng/carbon ở các tòa nhà ôn hòa/nóng ít nhiễu trên tập test ẩn so với R053 — cho thấy sự đánh đổi tinh tế giữa *bảo vệ tiện nghi tối đa* (R056) và *tối ưu cân bằng năng lượng–tiện nghi đa tòa nhà* (R053 `0.00922`).
3. **Làm mát trước theo giá điện TOU (`W2E/W2F`):**
   - *Dự định:* làm mát sớm lúc điện rẻ `16¢–18¢` để né giờ cao điểm `20¢` (`12h–19h`).
   - *Thực tế:* thua nặng **`-4,80%` đến `-16,31%`** trên `phoenix_5` và `singapore_3` do công suất quạt tăng theo lập phương lưu lượng ($P_{\text{fan}} \propto \dot{m}^3$) và phải kéo thêm 30% gió ngoài nóng, vượt xa chênh lệch giá điện 11%.
4. **Đếm người vào buổi sáng (`Morning Arrival Pigeonhole Closure`):**
   - *Dự định:* ghép đếm người vào buổi sáng `06h–12h` với người rời buổi chiều để suy ra phòng trống 0-người theo nguyên lý chuồng bồ câu.
   - *Thực tế:* thất bại vì quá độ bật AHU lúc `06:15–06:50` tạo nhiễu `sp0d = 0.40–3.09` trên mọi khí hậu, và chỉ cần bỏ sót 1 lượt rời đi buổi chiều thì cận dưới `arr_conf - dep_tot` không còn hợp lệ (`FALSE_EMPTY > 0`).
5. **Deadband Pulse-Coast (`R038`), siết `BASE_MARGIN` (`W4A/W5B`), `ML_RELEASE_COLD = 5.0 K` (`W4C`), và cộng dư nhiệt `estimate += th_next` trong `cold_weather` (`W3A/W5E`):**
   - Đều bị loại sau thực nghiệm dài hạn (gây hồi quy `denver_2 -0,55%`, tăng `dProd` toàn khí hậu, làm nguội sâu khối nhiệt Bắc Cực `-0,43%`, hoặc thoái lui trên 12 ngày `-42°C`).

---

## 5. Đường dẫn bằng chứng & mã nguồn chính trong repo

- **Policy chính:**
  - R051 (`0.00931`): `research/policies/responsive_ml_twostage.py`
  - R052: `research/policies/responsive_ml_graph_denoised.py`
  - R053 (`0.00922` — Best ML LB): `research/policies/responsive_ml_arctic_shield.py`
  - R054 (`0.00926`): `research/policies/responsive_ml_longhorizon.py`
  - R055: `research/policies/responsive_ml_frozen_denoised.py`
  - R056 (`0.00925` — Best Local): `research/policies/responsive_ml_arctic_denoised.py`
- **Huấn luyện ML & LOBO (chỉ 4 tòa dev):**
  - `research/training/ml-occupancy/collect_r055_dual_dataset.py`
  - `research/training/ml-occupancy/train_r055_dual_stack.py`
  - `research/rounds/round-055-ml-frozen-denoised/lobo-audit.json`
- **Unit tests:** `tests/test_r055_policy.py`, `tests/test_r056_policy.py`
- **Báo cáo & bằng chứng JSON từng vòng:** `research/findings.md` và các thư mục `research/rounds/round-051-*` đến `research/rounds/round-056-*`.
