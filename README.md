# neuralem-lab

Mô phỏng chính xác quy mô nhỏ cơ chế **Neural EM**: mạng một lớp chấm điểm
bằng khoảng cách dưới mất mát cạnh tranh mềm thực chất đang chạy EM qua
gradient descent, và phương trình điểm dừng của nó trích ra thuật toán phân
cụm tường minh — kèm biên giới nơi cập nhật trực tiếp tồn tại hay không.

Nguồn cảm hứng: Alan Oursland, *Converting Neural Architectures to
Clustering Algorithms*, arXiv:2612.33843 (nộp 21/12/2026). Chỉ đọc
abstract; mô hình dưới đây là **tái dựng tường minh**, không tuyên bố tái
lập chứng minh Lean 4 hay thí nghiệm của tác giả.

## Mô hình tái dựng

Mất mát cạnh tranh mềm trên các tâm `c_k`:

```
L(c) = -sum_i log sum_k K(||x_i - c_k||^2)
dL/dc_k = sum_i w_ik (c_k - x_i),   w_ik = -2 K'(d_ik) / sum_j K(d_ij)
```

Mọi điểm dừng có `sum_i w_ik > 0` đều thỏa cập nhật trực tiếp
`c_k = sum_i w_ik x_i / sum_i w_ik`. Nhân quyết định `w` là gì:

- **exp** `K(d) = exp(-beta d)`: `w_ik = 2 beta r_ik` — đúng responsibility
  mềm `r_ik = K_ik / sum_j K_ij`, đây là Soft K-Means cổ điển.
- **Cauchy** `K(d) = (1 + beta d)^-p`: `w_ik ∝ K(d_ik)^((p+1)/p) / S_i`
  (p=1 cho `K^2/S`, p=2 cho `K^(3/2)/S`, p=3 cho `K^(4/3)/S`).
- **tam giác** `K(d) = max(0, 1 - beta d)`: `w_ik = 2 beta / S_i` trong
  support, `0` ngoài support.

Nhân hữu tỉ giữ mọi thứ trong `fractions.Fraction` cho một bước chính xác;
lặp chính xác làm độ dài bit mẫu số tăng gấp đôi mỗi bước (đã đo: 6 bước
không kết thúc trong 60 giây ở beta lớn), nên điểm cố định được nghiên cứu
bằng float và dạng đóng trên cấu hình đối xứng. Thư viện chuẩn thuần.

## Phát hiện chính (7 điểm hai cụm + điểm cầu (2,2), K=2)

- **Chỉ nhân exp mới có trọng số gradient = responsibility.** Với Cauchy
  p=1, beta=1, một bước từ tâm (0,0)/(5,5): cập nhật theo responsibility
  cho (0,816; 0,816)/(3,974; 3,974), cập nhật đúng theo gradient cho
  (0,321; 0,321)/(4,339; 4,339) — trọng số `K^2` tập trung hơn hẳn.
  Chuyển đổi ngây thơ "EM = trung bình theo responsibility" sai cho mọi
  nhân hữu tỉ; số mũ `(p+1)/p` là phần phải trích ra.
- **Cập nhật trực tiếp thắng gradient descent và không có learning rate để
  phân kỳ:** beta=1, EM hội tụ 6 vòng, GD tốt nhất 26 vòng (eta=0,1),
  eta=0,5 phân kỳ; beta=4, EM 2 vòng, GD phân kỳ từ eta=0,1; beta=16, EM
  2 vòng, GD phân kỳ từ eta=0,05. EM và GD hội tụ về cùng loss (kiểm chứng
  trong test, khớp 6 chữ số thập phân).
- **Ngưỡng nhiệt độ sụp cụm dạng đóng:** hai điểm `+-a`, hai tâm `+-c`,
  nhân Cauchy p=1: ánh xạ `c' = 2 beta a^2 c / (1 + beta (a^2 + c^2))`,
  điểm cố định tách cụm `c^2 = a^2 - 1/beta` tồn tại iff `beta a^2 > 1`;
  độ dốc tại tâm sụp `c=0` vượt 1 đúng tại cùng ngưỡng. Trên dữ liệu 7
  điểm nhân exp, beta=0,05 làm cả hai tâm sụp về trung bình toàn cục
  (16/7, 16/7) sau 76 vòng — mà gán cứng theo hòa vẫn trùng oracle, nên
  chỉ nhìn nhãn sẽ không thấy cụm đã sụp.
- **Giới hạn beta lớn = k-means cứng:** oracle vét cạn phân hoạch cho SSE
  tối ưu `41/6`, điểm cầu (2,2) thuộc cụm trái, tâm cứng (3/4, 3/4) và
  (13/3, 13/3); điểm cố định mềm beta=64 trùng các tâm này tới 9 chữ số.
  Loss mềm beta=1 tại điểm cố định là 6,832908, sát SSE cứng 6,833333.
- **Cụm chết chính xác chỉ với nhân support hữu hạn:** nhân tam giác, tâm
  tại (100,100) có trọng số đúng 0, đứng yên vĩnh viễn — mọi vị trí đều
  stationary. Nhân Cauchy cùng vị trí bị kéo về (4,08; 4,08) sau một bước
  vì đuôi nặng không bao giờ cho trọng số 0.
- **Tâm trùng tại trung bình toàn cục:** với nhân exp, responsibility hằng
  1/2 nên đó là điểm dừng chính xác (yên ngựa); với nhân Cauchy trọng số
  phụ thuộc khoảng cách nên trung bình toàn cục **không** stationary —
  residual chính xác khác 0 và cập nhật kéo tâm đi.
- **Biến thể hình học:** L1 (Soft K-Medians) stationarity là một khoảng
  đóng — hai điểm 0 và 2 trọng số bằng nhau thì mọi `c in [0,2]` đều tối
  ưu, cập nhật trực tiếp không duy nhất. K-Attention: hướng key là trung
  bình có trọng số (chính xác, chưa chuẩn hoá (11/5, 13/5), norm² 58/5),
  value là hồi quy hạt nhân chính xác 45/2. Soft K-Lines: hướng là vector
  riêng trội của hiệp phương sai có trọng số; discriminant 13/9 không
  phải số chính phương nên trị riêng vô tỉ — không tồn tại cập nhật trực
  tiếp hữu tỉ, đây là biên khả giải.

## Chạy

```
python3 -m unittest discover -s tests   # 20 test
python3 benchmarks/benchmark.py         # 8 bảng
```

## English summary

Exact small-scale simulation of Neural EM conversion (inspired by
arXiv:2612.33843, abstract only; explicit reconstruction). For the
soft-competition loss `-sum log sum K(||x-c_k||^2)`, stationarity gives a
direct weighted-mean update, but the weights equal soft responsibilities
only for the exponential kernel: Cauchy kernels `K=(1+beta d)^-p` give
weights proportional to `K^((p+1)/p)`, and triangular kernels give exact
dead clusters. EM direct updates converge in 2-6 iterations where gradient
descent needs 26+ and diverges past a learning-rate threshold that shrinks
with beta. Symmetric two-point analysis yields a closed-form collapse
threshold `beta a^2 = 1` with split fixed points `c^2 = a^2 - 1/beta`;
below threshold both centers collapse to the global mean while hard labels
still match the exhaustive oracle (SSE 41/6). L1 stationarity is an
interval (non-unique update), K-Attention key/value updates are exact
weighted means, and soft k-lines directions are generally irrational
eigenvectors — the solvability boundary. Pure standard library, exact
`Fraction` arithmetic where stated.
