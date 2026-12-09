import math
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from stage1_transfer_function import normalize_coefficients


def inverse_z_residuez(b, a, num_samples=30, tol=1e-6):
    """
    Thực hiện biến đổi Z ngược của H(z) = B(z)/A(z) cho hệ LTI nhân quả
    bằng phân tích phân thức tối giản (scipy.signal.residuez).
    """
    r, p, k = signal.residuez(b, a)
    n = np.arange(num_samples)
    h = np.zeros(num_samples, dtype=complex)

    # 1. Đóng góp của phần đa thức trực tiếp k[j] * z^(-j) <-> k[j] * delta[n - j]
    for j, kj in enumerate(k):
        if j < num_samples:
            h[j] += kj

    # 2. Xác định bội số (multiplicity) của từng điểm cực từ kết quả residuez
    multiplicities = []
    for i in range(len(p)):
        if i > 0 and abs(p[i] - p[i - 1]) < tol:
            multiplicities.append(multiplicities[-1] + 1)
        else:
            multiplicities.append(1)

    # 3. Cộng đóng góp của từng phân thức r_i / (1 - p_i * z^-1)^m
    # Biến đổi Z ngược nhân quả: C(n + m - 1, m - 1) * (p_i)^n * u[n]
    for ri, pi, m in zip(r, p, multiplicities):
        binom_coeffs = np.array([math.comb(int(ni) + m - 1, m - 1) for ni in n], dtype=float)
        h += ri * binom_coeffs * (pi ** n)

    # Khử sai số phần ảo rất nhỏ (~1e-16) khi ghép các cặp cực phức liên hợp
    h_real = np.real_if_close(h, tol=1e5).real
    return r, p, k, multiplicities, n, h_real


def format_impulse_expression(r, p, k, multiplicities, tol=1e-6):
    """Tạo chuỗi biểu thức giải tích gần đúng của h[n] để in ra màn hình."""
    terms = []

    # Phần xung delta[n - j]
    for j, kj in enumerate(k):
        if abs(kj) > tol:
            if j == 0:
                terms.append(f"{kj.real:.4g}·δ[n]")
            else:
                terms.append(f"{kj.real:.4g}·δ[n-{j}]")

    # Phần cực thực và cặp cực phức liên hợp
    for ri, pi, m in zip(r, p, multiplicities):
        if abs(ri) <= tol:
            continue

        # Hệ số tổ hợp cho cực bội m >= 2
        if m == 1:
            poly_prefix = ""
        elif m == 2:
            poly_prefix = "(n+1)·"
        else:
            poly_prefix = f"C(n+{m-1},{m-1})·"

        if abs(pi.imag) <= tol:
            # Cực thực
            terms.append(f"{ri.real:.4g}·{poly_prefix}({pi.real:.4g})^n·u[n]")
        elif pi.imag > tol:
            # Cặp cực phức liên hợp: r*p^n + r*'(p*')^n = 2|r|·|p|^n·cos(n*theta + phi)
            mag_r = 2.0 * abs(ri)
            mag_p = abs(pi)
            theta = np.angle(pi)
            phi = np.angle(ri)
            sign_phi = "+" if phi >= 0 else "-"
            terms.append(
                f"{mag_r:.4g}·{poly_prefix}({mag_p:.4g})^n·"
                f"cos({theta:.4g}n {sign_phi} {abs(phi):.4g})·u[n]"
            )
        # Bỏ qua cực có phần ảo âm vì đã gộp chung với cực liên hợp phần ảo dương

    return " + ".join(terms).replace("+ -", "- ") if terms else "0"


def compute_step_response(h):
    """Tính đáp ứng nhảy s[n] = sum_{k=0}^{n} h[k] cho hệ nhân quả."""
    return np.cumsum(h)


def plot_time_responses(n, h, s, title="Đáp ứng miền thời gian"):
    """Vẽ đồ thị rời rạc của đáp ứng xung h[n] và đáp ứng nhảy s[n]."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # Đồ thị đáp ứng xung h[n]
    axes[0].stem(n, h, basefmt="k-")
    axes[0].set_ylabel("h[n]")
    axes[0].set_title(f"{title} — Đáp ứng xung h[n]")
    axes[0].grid(True, linestyle=":", alpha=0.7)

    # Đồ thị đáp ứng nhảy s[n]
    axes[1].stem(n, s, linefmt="g-", markerfmt="go", basefmt="k-")
    axes[1].set_xlabel("Chỉ số mẫu n")
    axes[1].set_ylabel("s[n]")
    axes[1].set_title(f"{title} — Đáp ứng nhảy s[n]")
    axes[1].grid(True, linestyle=":", alpha=0.7)

    plt.tight_layout()
    plt.show()


def analyze_stage3(b_in, a_in, num_samples=25, name="Hệ thống"):
    print("=" * 60)
    print(f"GIAI ĐOẠN 3 — PHÂN TÍCH MIỀN THỜI GIAN: {name}")
    b, a = normalize_coefficients(b_in, a_in)

    # 1. Biến đổi Z ngược bằng residuez
    r, p, k, mults, n, h_z = inverse_z_residuez(b, a, num_samples=num_samples)
    s_z = compute_step_response(h_z)

    # 2. Kiểm chứng chéo bằng mô phỏng trực tiếp phương trình sai phân (lfilter)
    delta = np.zeros(num_samples)
    delta[0] = 1.0
    h_sim = signal.lfilter(b, a, delta)
    max_err = np.max(np.abs(h_z - h_sim))

    # 3. In kết quả phân tích phân thức và biểu thức h[n]
    print(f"  Thặng dư (r):     {np.round(r, 4)}")
    print(f"  Điểm cực (p):     {np.round(p, 4)}")
    print(f"  Phần trực tiếp k: {np.round(k, 4)}")
    print(f"  Biểu thức h[n]:   {format_impulse_expression(r, p, k, mults)}")
    print(f"  5 mẫu đầu h[n]:   {np.round(h_z[:5], 4)}")
    print(f"  5 mẫu đầu s[n]:   {np.round(s_z[:5], 4)}")
    print(f"  Sai số đối chiếu với phương trình sai phân: {max_err:.2e}")

    # 4. Vẽ đồ thị h[n] và s[n]
    plot_time_responses(n, h_z, s_z, title=name)


if __name__ == "__main__":
    # Test 1: Hệ bậc 1 ổn định: y[n] - 0.5y[n-1] = x[n] + x[n-1]
    analyze_stage3([1, 1], [1, -0.5], num_samples=20, name="Hệ bậc 1 ổn định")

    # Test 2: Hệ bậc 2 ổn định (2 cực thực): y[n] - 0.9y[n-1] + 0.2y[n-2] = x[n] - x[n-1]
    analyze_stage3([1, -1], [1, -0.9, 0.2], num_samples=25, name="Hệ bậc 2 (cực thực)")

    # Test 3: Hệ bậc 2 dao động tắt dần (cặp cực phức liên hợp): y[n] - 0.8y[n-1] + 0.64y[n-2] = x[n]
    analyze_stage3([1], [1, -0.8, 0.64], num_samples=30, name="Hệ bậc 2 (cực phức liên hợp)")