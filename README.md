# SPE-Transformer

**SPE-Transformer** là dự án dự báo chuỗi thời gian dùng kiến trúc **channel-independent Transformer** kết hợp 3 novelty theo hướng **signal processing**:

- **N1** — Learnable Causal Digital Filter Bank
- **N2** — Multi-band Frequency Decomposition
- **N3** — Phase-Aware Cross-Variate Attention

Repo này đồng thời cung cấp **baseline vanilla Transformer**, **ablation study đầy đủ**, pipeline chạy benchmark trên nhiều bộ dữ liệu, và script tổng hợp kết quả để so sánh đóng góp của từng novelty.

---

## 1. Mục tiêu dự án

Mục tiêu của dự án là kiểm chứng xem việc đưa các thành phần xử lý tín hiệu vào backbone Transformer có cải thiện chất lượng dự báo chuỗi thời gian hay không, thông qua:

- so sánh trực tiếp với **baseline Transformer** cùng quy mô,
- đánh giá trên cả **univariate forecasting (S mode)** và **multivariate forecasting (M mode)**,
- thực hiện **ablation study** cho từng novelty,
- tổng hợp kết quả dưới dạng **JSON / CSV / biểu đồ** để phục vụ báo cáo.

---

## 2. Điểm nổi bật kỹ thuật

### N1 — Learnable Causal Digital Filter Bank
Thay `Linear(1, d_model)` bằng **4 nhánh Conv1D causal** với dilation `[1, 2, 4, 8]` để trích xuất đặc trưng theo nhiều thang thời gian.

### N2 — Multi-band Frequency Decomposition
Biến đổi đặc trưng sang miền tần số bằng **RFFT**, chia thành nhiều band, học **amplitude + phase modulation** cho từng band, sau đó đưa về miền thời gian bằng **iFFT**.

### N3 — Phase-Aware Cross-Variate Attention
Mô hình hóa quan hệ giữa các biến bằng **cross-variate attention** có thêm **spectral coherence bias**. Thành phần này chỉ hoạt động khi `C > 1`.

### Baseline Transformer
Repo có sẵn **baseline vanilla Transformer** để làm đối chứng công bằng, dùng cùng cấu hình huấn luyện và cùng forecasting head.

---

## 3. Luồng kiến trúc

```text
Input x (B, L, C)
  -> RevIN
  -> reshape thành (B*C, L, 1)
  -> N1: Causal Filter Bank
  -> [N2: Multi-band Spectral Block + N3: Cross-Variate Attention] x n_layers
  -> LayerNorm
  -> Linear(L -> pred_len)
  -> Linear(d_model -> 1)
  -> reshape thành (B, pred_len, C)
  -> RevIN denormalize
  -> Output
```

### Các biến thể ablation

| Variant | N1 | N2 | N3 |
|---|---|---|---|
| `full` | Causal Filter Bank | Multi-band | Phase-Aware |
| `no_n1` | Linear embedding | Multi-band | Phase-Aware |
| `no_n2` | Causal Filter Bank | Simple FFN | Phase-Aware |
| `no_n3` | Causal Filter Bank | Multi-band | Skip |
| `baseline` | Linear embedding | Temporal self-attention + FFN | Skip |

---

## 4. Bộ dữ liệu và thiết lập

### Bộ dữ liệu

- **ETTh1**
- **ETTm1**
- **Electricity**
- **Weather**

Script `data/download.py` tự động tải dữ liệu về thư mục `data/`.

### Cấu hình mặc định

| Tham số | Giá trị |
|---|---:|
| `seq_len` | 96 |
| `d_model` | 64 |
| `d_ff` | 128 |
| `n_layers` | 2 |
| `n_heads` | 4 |
| `n_filter_scales` | 4 |
| `n_freq_bands` | 3 |
| `dropout` | 0.2 |
| `lr` | 5e-4 |
| `weight_decay` | 1e-2 |
| `max_epochs` | 100 |
| `patience` | 15 |
| `grad_clip` | 1.0 |
| `seed` | 42 |

Batch size theo dataset:

- `ETTh1 = 64`
- `ETTm1 = 64`
- `Electricity = 16`
- `Weather = 32`

GPU path được tối ưu cho mixed precision; riêng các phép **FFT luôn chạy ở float32** để ổn định số học.

---

## 5. Cấu trúc repo

```text
SPE-Transformer/
├── data/                    # tải và nạp dữ liệu
├── exp/                     # training / evaluation loop
├── models/                  # SPE-Transformer và baseline Transformer
├── scripts/                 # script tổng hợp kết quả, vẽ biểu đồ
├── utils/                   # metrics, plotting, early stopping, helper
├── run.py                   # chạy 1 thí nghiệm đơn lẻ
├── run_phase_S.sh           # Benchmark S mode (univariate)
├── run_phase_M.sh           # Benchmark M mode (multivariate)
├── SPEC_FINAL.md            # đặc tả cuối cùng của mô hình
├── ARCHITECTURE_DETAIL.md   # mô tả chi tiết kiến trúc
├── REPORT.md                # báo cáo tổng kết
└── result.csv               # bảng kết quả tổng hợp
```

---

## 6. Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Phụ thuộc chính:

- PyTorch
- NumPy
- Pandas
- Matplotlib
- scikit-learn

---

## 7. Cách chạy

### Tải dữ liệu

```bash
python data/download.py
```

### Chạy một thí nghiệm đơn lẻ

```bash
python run.py --dataset ETTh1 --pred_len 96 --mode M --ablation full
```

Ví dụ một số lựa chọn:

- `--dataset`: `ETTh1 | ETTm1 | Electricity | Weather`
- `--mode`: `S | M`
- `--ablation`: `full | no_n1 | no_n2 | no_n3 | baseline`

### Chạy benchmark S mode (univariate)

```bash
bash run_phase_S.sh
```

- `4 datasets × pred_len=96 × 4 variants = 16 runs`
- Không có `no_n3` vì S mode chỉ có 1 biến (C=1)

### Chạy benchmark M mode (multivariate)

```bash
bash run_phase_M.sh
```

- `4 datasets × 3 pred_lens × 5 variants = 60 runs`
- Bao gồm đầy đủ cả 5 biến thể ablation

### Tổng hợp kết quả và vẽ biểu đồ

```bash
python scripts/analyze_ablation.py
```

---

## 8. Định dạng đầu ra

Sau khi chạy, repo sinh ra các artifact chính trong thư mục `results/`:

- `results/*.json` — kết quả chi tiết cho từng run
- `results/*_dynamics.png` — biểu đồ động học huấn luyện
- `results/benchmark_summary.csv` — bảng benchmark tổng hợp
- `results/ablation_chart.png` — biểu đồ so sánh ablation

Mỗi file JSON chứa các trường như:

- dataset / mode / pred_len / variant
- `test_mse`, `test_mae`, `test_rmse`
- `best_epoch`, `total_epochs`
- `training_time_seconds`
- `n_params`
- thống kê chẩn đoán cho N1 / N2 / N3

---

## 9. Kết quả tiêu biểu

Dưới đây là một số kết quả MSE nổi bật từ `result.csv` hiện có trong repo.

### S mode, `pred_len = 96`

| Dataset | Full | Baseline | Nhận xét |
|---|---:|---:|---|
| ETTh1 | **0.0532** | 0.0616 | SPE tốt hơn rõ rệt |
| ETTm1 | 0.0300 | **0.0288** | Baseline nhỉnh hơn nhẹ |
| Electricity | **0.3370** | 0.4300 | SPE cải thiện mạnh |
| Weather | **0.00131** | 0.00142 | SPE tốt hơn |

### M mode, `pred_len = 96`

| Dataset | Full | Baseline | Nhận xét |
|---|---:|---:|---|
| ETTh1 | 0.3920 | **0.3760** | Baseline tốt hơn trên tập nhỏ |
| ETTm1 | **0.3220** | 0.3380 | SPE tốt hơn |
| Electricity | **0.1550** | 0.1660 | SPE tốt hơn |
| Weather | **0.1630** | 0.1660 | SPE tốt hơn |

### Nhận xét nhanh

- **N2** là novelty có tín hiệu đóng góp rõ nhất và ổn định nhất.
- **S mode** là thiết lập mà SPE-Transformer thể hiện rất tốt, đặc biệt trên **Electricity** và **ETTh1**.
- Trong **M mode**, mô hình cho kết quả tốt trên **ETTm1**, **Electricity** và **Weather**, nhưng không phải lúc nào cũng vượt baseline trên **ETTh1**.
- Repo đã tích hợp sẵn đầy đủ pipeline để tiếp tục phân tích ablation và tổng hợp báo cáo.

---

## 10. Khi nào nên dùng repo này

Repo phù hợp nếu cần:

- một baseline thực nghiệm cho **time series forecasting**,
- một ví dụ hoàn chỉnh về cách kết hợp **miền thời gian + miền tần số** trong Transformer,
- một codebase có sẵn **ablation study** và benchmark pipeline,
- tài liệu đủ rõ để dùng cho **đồ án, báo cáo nghiên cứu hoặc demo GitHub**.

---

## 11. Tài liệu trong repo

- `SPEC_FINAL.md` — đặc tả cuối cùng của mô hình và benchmark
- `ARCHITECTURE_DETAIL.md` — diễn giải kiến trúc chi tiết hơn
- `REPORT.md` — báo cáo tổng kết và nhận xét thực nghiệm

---

## 12. Tóm tắt

SPE-Transformer là một repo nghiên cứu thực nghiệm tập trung vào việc đưa **signal processing** vào Transformer cho bài toán dự báo chuỗi thời gian. Điểm mạnh của repo là có **kiến trúc rõ ràng**, **baseline đối chứng**, **ablation đầy đủ**, **script chạy benchmark**, và **pipeline tổng hợp kết quả** đủ tốt để trình bày trên GitHub hoặc dùng trong báo cáo học thuật.
