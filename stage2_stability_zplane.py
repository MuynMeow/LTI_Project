import numpy as np
import matplotlib.pyplot as plt
from stage1_transfer_function import normalize_coefficients


def find_zeros_poles(b, a):
    """Tìm các điểm không (zeros) và điểm cực (poles) của H(z)."""
    # Bù số 0 vào cuối mảng ngắn hơn để giữ đúng các cực/không tại gốc z = 0
    max_len = max(len(b), len(a))
    b_pad = np.pad(b, (0, max_len - len(b)), mode="constant")
    a_pad = np.pad(a, (0, max_len - len(a)), mode="constant")

    zeros = np.roots(b_pad)
    poles = np.roots(a_pad)
    return zeros, poles


def jury_stability_test(a, tol=1e-12):
    """
    Kiểm tra tính ổn định BIBO của hệ LTI nhân quả theo tiêu chuẩn Jury.
    Đa thức mẫu số: A(z) = a[0]*z^N + a[1]*z^(N-1) + ... + a[N] (với a[0] > 0).
    Trả về: (is_stable, jury_table, report_lines)
    """
    a = np.array(a, dtype=float)
    report = []

    # Chuẩn hóa để hệ số bậc cao nhất dương
    if a[0] < 0:
        a = -a

    # Loại bỏ các số 0 ở cuối (tương ứng các điểm cực tại z = 0, luôn ổn định)
    while len(a) > 1 and abs(a[-1]) <= tol:
        a = a[:-1]

    N = len(a) - 1
    if N == 0:
        report.append("Hệ thống FIR (N = 0, không có cực ngoài gốc) -> Luôn ỔN ĐỊNH.")
        return True, [], report

    # Chuyển sang thứ tự tăng dần của z: c = [c_0, c_1, ..., c_N] = [a_N, ..., a_0]
    c = a[::-1]

    # Điều kiện cần 1: A(1) > 0
    val_1 = np.sum(c)
    cond1 = val_1 > tol
    report.append(f"Điều kiện 1: A(1) = {val_1:.6g} > 0  --> {'Đạt' if cond1 else 'Không đạt'}")

    # Điều kiện cần 2: (-1)^N * A(-1) > 0
    powers = np.arange(N + 1)
    val_neg1 = ((-1) ** N) * np.sum(c * ((-1) ** powers))
    cond2 = val_neg1 > tol
    report.append(f"Điều kiện 2: (-1)^N * A(-1) = {val_neg1:.6g} > 0  --> {'Đạt' if cond2 else 'Không đạt'}")

    if not (cond1 and cond2):
        return False, [c], report

    if N == 1:
        report.append("Hệ bậc 1 thỏa mãn 2 điều kiện đầu -> ỔN ĐỊNH.")
        return True, [c], report

    # Điều kiện cần 3 (Hàng 1 bảng Jury): |c_0| < c_N
    cond3 = abs(c[0]) < c[-1] - tol
    report.append(f"Điều kiện 3 (Hàng 1): |c_0| = {abs(c[0]):.6g} < c_N = {c[-1]:.6g}  --> {'Đạt' if cond3 else 'Không đạt'}")

    table = [c, c[::-1]]
    if not cond3:
        return False, table, report

    # Dựng các hàng tiếp theo của bảng Jury cho N >= 3
    current_row = c
    step = 1
    while len(current_row) > 3:
        m = len(current_row) - 1
        next_row = np.array([
            current_row[0] * current_row[k] - current_row[m] * current_row[m - k]
            for k in range(m)
        ])
        table.append(next_row)
        table.append(next_row[::-1])

        ok = abs(next_row[0]) > abs(next_row[-1]) + tol
        report.append(
            f"Điều kiện bảng (Bước {step}): |r_0| = {abs(next_row[0]):.6g} > "
            f"|r_{m-1}| = {abs(next_row[-1]):.6g}  --> {'Đạt' if ok else 'Không đạt'}"
        )
        if not ok:
            return False, table, report

        current_row = next_row
        step += 1

    return True, table, report


def plot_zplane(b, a, title="Biểu đồ Cực - Không (Z-Plane)"):
    """Vẽ các điểm cực (x), điểm không (o) và vòng tròn đơn vị |z| = 1."""
    zeros, poles = find_zeros_poles(b, a)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Vẽ vòng tròn đơn vị |z| = 1
    unit_circle = plt.Circle((0, 0), 1.0, color="gray", fill=False, linestyle="--", linewidth=1.2)
    ax.add_patch(unit_circle)

    # Vẽ trục thực và trục ảo
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)

    # Vẽ điểm không (o) và điểm cực (x)
    if len(zeros) > 0:
        ax.scatter(zeros.real, zeros.imag, s=80, facecolors="none", edgecolors="blue",
                   linewidths=2, marker="o", label="Điểm không (Zeros)", zorder=3)
    if len(poles) > 0:
        ax.scatter(poles.real, poles.imag, s=80, color="red",
                   linewidths=2, marker="x", label="Điểm cực (Poles)", zorder=4)

    # Căn chỉnh khung nhìn tự động để thấy rõ cả vòng tròn đơn vị và cực ở ngoài
    all_pts = np.concatenate([zeros, poles, [1 + 0j, -1 + 0j, 1j, -1j]])
    max_val = max(1.2, np.max(np.abs(all_pts)) * 1.2)
    ax.set_xlim(-max_val, max_val)
    ax.set_ylim(-max_val, max_val)
    ax.set_aspect("equal", adjustable="box")

    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_xlabel("Phần thực Re(z)")
    ax.set_ylabel("Phần ảo Im(z)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def analyze_stage2(b_in, a_in, name="Hệ thống"):
    print("=" * 55)
    print(f"PHÂN TÍCH: {name}")
    b, a = normalize_coefficients(b_in, a_in)
    zeros, poles = find_zeros_poles(b, a)

    # 1. Chạy tiêu chuẩn Jury
    is_stable_jury, table, report = jury_stability_test(a)
    for line in report:
        print("  ", line)

    # 2. Đối chiếu chéo bằng mô-đun các điểm cực
    max_pole_mag = np.max(np.abs(poles)) if len(poles) > 0 else 0.0
    is_stable_roots = max_pole_mag < 1.0 - 1e-12

    print(f"  -> Các điểm không: {np.round(zeros, 4)}")
    print(f"  -> Các điểm cực:   {np.round(poles, 4)} (max |p| = {max_pole_mag:.4f})")
    print(f"  => KẾT LUẬN JURY:  {'ỔN ĐỊNH' if is_stable_jury else 'KHÔNG ỔN ĐỊNH'}")
    print(f"  => ĐỐI CHIẾU CỰC:  {'Khớp' if is_stable_jury == is_stable_roots else 'Lệch!'}")

    # 3. Vẽ mặt phẳng Z
    status = "Ổn định" if is_stable_jury else "Không ổn định"
    plot_zplane(b, a, title=f"{name} ({status})")


if __name__ == "__main__":
    # Test 1: Hệ bậc 2 ổn định: y[n] - 0.9y[n-1] + 0.2y[n-2] = x[n] - x[n-1]
    analyze_stage2([1, -1], [1, -0.9, 0.2], name="Hệ bậc 2 ổn định")

    # Test 2: Hệ bậc 3 không ổn định: A(z) = z^3 - 0.5z^2 + 1.2z - 0.6
    analyze_stage2([1, 0.5], [1, -0.5, 1.2, -0.6], name="Hệ bậc 3 không ổn định")