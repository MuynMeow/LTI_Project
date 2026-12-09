import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from stage1_transfer_function import normalize_coefficients


def _fmt_num(val, tol=1e-12):
    """Định dạng hệ số gọn đẹp, tránh hiện '-0'."""
    if abs(val) < tol:
        return "0"
    return f"{val:.4g}"


def _draw_arrow(ax, x1, y1, x2, y2):
    """Vẽ đoạn thẳng có mũi tên hướng từ (x1, y1) tới (x2, y2)."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.3, shrinkA=0, shrinkB=0),
        zorder=2,
    )


def _draw_gain_branch(ax, x1, x2, y, label, to_adder=True, r=0.24):
    """Vẽ nhánh ngang có hệ số nhân và mũi tên chỉ chiều tín hiệu."""
    x_end = (x2 - r if x2 > x1 else x2 + r) if to_adder else x2
    x_mid = 0.5 * (x1 + x_end)

    ax.plot([x1, x_end], [y, y], color="black", lw=1.3, zorder=2)

    dx = 0.01 if x_end > x1 else -0.01
    ax.annotate(
        "",
        xy=(x_mid + dx, y),
        xytext=(x_mid - dx, y),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2, mutation_scale=12),
        zorder=3,
    )

    if to_adder:
        _draw_arrow(ax, x_mid, y, x_end, y)

    ax.text(
        x_mid,
        y + 0.18,
        label,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#0B5394",
        fontweight="bold",
    )


def _draw_adder(ax, x, y, r=0.24):
    """Vẽ phần tử cộng hình tròn có dấu '+'."""
    circle = Circle((x, y), r, facecolor="white", edgecolor="black", lw=1.4, zorder=4)
    ax.add_patch(circle)
    ax.text(x, y, "+", ha="center", va="center", fontsize=12, fontweight="bold", zorder=5)


def _draw_delay_chain(ax, x, count, dy=1.6, delay_label=r"$z^{-1}$", box_w=0.75, box_h=0.65, tap_rows=None):
    """Vẽ chuỗi thẳng đứng gồm 'count' khối trễ tại hoành độ x; chỉ chấm nút ở các hàng có nhánh rẽ."""
    for k in range(1, count + 1):
        y_top = -(k - 1) * dy
        y_bot = -k * dy
        y_mid = 0.5 * (y_top + y_bot)

        if tap_rows is None or (k - 1) in tap_rows:
            ax.plot(x, y_top, "ko", markersize=4, zorder=5)

        _draw_arrow(ax, x, y_top, x, y_mid + box_h / 2)

        rect = Rectangle(
            (x - box_w / 2, y_mid - box_h / 2),
            box_w,
            box_h,
            facecolor="#F4F6F9",
            edgecolor="black",
            lw=1.3,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x, y_mid, delay_label, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)

        ax.plot([x, x], [y_mid - box_h / 2, y_bot], color="black", lw=1.3, zorder=2)

    if count > 0 and (tap_rows is None or count in tap_rows):
        ax.plot(x, -count * dy, "ko", markersize=4, zorder=5)


def _draw_feedforward_branches(ax, x_tap, x_add, b, active_b, dy=1.6, r=0.24):
    """
    Vẽ nhánh truyền thẳng b_k (chỉ vẽ các chỉ số trong active_b khác 0).
    Trả về tọa độ x tại y=0 để nối tiếp sang khối sau.
    """
    if not active_b:
        _draw_gain_branch(ax, x_tap, x_add, 0, "0", to_adder=False)
        return x_add

    if len(active_b) == 1:
        k = active_b[0]
        _draw_gain_branch(ax, x_tap, x_add, -k * dy, _fmt_num(b[k]), to_adder=False)
        if k > 0:
            ax.plot([x_add, x_add], [-k * dy, 0], color="black", lw=1.3, zorder=2)
        return x_add

    # Có từ 2 nhánh khác 0 trở lên: nhánh dưới cùng vòng lên, các nhánh trên có bộ cộng
    k_last = active_b[-1]
    _draw_gain_branch(ax, x_tap, x_add, -k_last * dy, _fmt_num(b[k_last]), to_adder=False)

    for k in active_b[:-1]:
        _draw_adder(ax, x_add, -k * dy, r=r)
        _draw_gain_branch(ax, x_tap, x_add, -k * dy, _fmt_num(b[k]), to_adder=True, r=r)

    # Nối dọc từ dưới lên trên giữa các hàng đang hoạt động
    for i in range(len(active_b) - 1, 0, -1):
        k_from = active_b[i]
        k_to = active_b[i - 1]
        y_start = -k_from * dy if k_from == k_last else -k_from * dy + r
        y_end = -k_to * dy - r
        _draw_arrow(ax, x_add, y_start, x_add, y_end)

    # Nếu b_0 = 0 (bộ cộng cao nhất nằm dưới hàng 0), kéo dây thẳng lên y = 0
    if active_b[0] == 0:
        return x_add + r
    else:
        ax.plot([x_add, x_add], [-active_b[0] * dy + r, 0], color="black", lw=1.3, zorder=2)
        return x_add


def _draw_feedback_branches(ax, x_tap, x_add, a, active_a, dy=1.6, r=0.24):
    """Vẽ nhánh hồi tiếp -a_k (chỉ vẽ các chỉ số trong active_a khác 0)."""
    if not active_a:
        return

    # Hàng 0 luôn có bộ cộng để cộng tín hiệu vào với tổng hồi tiếp
    _draw_adder(ax, x_add, 0, r=r)
    k_last = active_a[-1]

    # Nhánh dưới cùng vòng lên
    _draw_gain_branch(ax, x_tap, x_add, -k_last * dy, _fmt_num(-a[k_last]), to_adder=False)

    # Các nhánh trung gian khác 0 có bộ cộng riêng
    for k in active_a[:-1]:
        _draw_adder(ax, x_add, -k * dy, r=r)
        _draw_gain_branch(ax, x_tap, x_add, -k * dy, _fmt_num(-a[k]), to_adder=True, r=r)

    # Nối dọc từ nhánh dưới cùng lần lượt lên bộ cộng hàng 0
    chain = [0] + active_a
    for i in range(len(chain) - 1, 0, -1):
        k_from = chain[i]
        k_to = chain[i - 1]
        y_start = -k_from * dy if k_from == k_last else -k_from * dy + r
        y_end = -k_to * dy - r
        _draw_arrow(ax, x_add, y_start, x_add, y_end)


def draw_direct_form_1(ax, b, a, delay_label=r"$z^{-1}$", tol=1e-12):
    """Vẽ sơ đồ khối Dạng trực tiếp I (bỏ qua các nhánh có hệ số = 0)."""
    active_b = [k for k in range(len(b)) if abs(b[k]) > tol]
    active_a = [k for k in range(1, len(a)) if abs(a[k]) > tol]
    M_eff = active_b[-1] if active_b else 0
    N_eff = active_a[-1] if active_a else 0

    dy = 1.6
    r = 0.24
    x_in, x_tap_b, x_add_b = 0.0, 1.3, 4.1
    x_add_a, x_tap_a, x_out = 5.9, 8.7, 10.0

    # --- 1. Đầu vào x[n] ---
    ax.text(x_in - 0.15, 0, r"$x[n]$", ha="right", va="center", fontsize=11, fontweight="bold")
    _draw_arrow(ax, x_in, 0, x_tap_b, 0)

    # --- 2. Nhánh truyền thẳng (b_k != 0) ---
    _draw_delay_chain(ax, x_tap_b, M_eff, dy=dy, delay_label=delay_label, tap_rows=set(active_b))
    x_start_mid = _draw_feedforward_branches(ax, x_tap_b, x_add_b, b, active_b, dy=dy, r=r)

    # --- 3. Đường nối giữa khối b và khối a ---
    x_end_mid = x_add_a - r if N_eff > 0 else x_tap_a
    _draw_arrow(ax, x_start_mid, 0, x_end_mid, 0)

    # --- 4. Nhánh hồi tiếp (-a_k != 0) ---
    if N_eff > 0:
        _draw_delay_chain(ax, x_tap_a, N_eff, dy=dy, delay_label=delay_label, tap_rows={0} | set(active_a))
        ax.plot([x_add_a + r, x_tap_a], [0, 0], color="black", lw=1.3, zorder=2)
        _draw_feedback_branches(ax, x_tap_a, x_add_a, a, active_a, dy=dy, r=r)

    # --- 5. Đầu ra y[n] ---
    _draw_arrow(ax, x_tap_a, 0, x_out, 0)
    ax.text(x_out + 0.15, 0, r"$y[n]$", ha="left", va="center", fontsize=11, fontweight="bold")

    max_order = max(M_eff, N_eff, 1)
    ax.set_xlim(-1.0, x_out + 1.1)
    ax.set_ylim(-max_order * dy - 0.8, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Dạng trực tiếp I ({M_eff + N_eff} bộ trễ)", fontsize=12, fontweight="bold")


def draw_direct_form_2(ax, b, a, delay_label=r"$z^{-1}$", tol=1e-12):
    """Vẽ sơ đồ khối Dạng trực tiếp II (bỏ qua các nhánh có hệ số = 0)."""
    active_b = [k for k in range(len(b)) if abs(b[k]) > tol]
    active_a = [k for k in range(1, len(a)) if abs(a[k]) > tol]
    M_eff = active_b[-1] if active_b else 0
    N_eff = active_a[-1] if active_a else 0
    K_eff = max(M_eff, N_eff)

    dy = 1.6
    r = 0.24
    x_in, x_add_a, x_mid, x_add_b, x_out = 0.0, 1.8, 4.8, 7.8, 9.4

    # --- 1. Đầu vào x[n] & nhánh hồi tiếp bên trái (-a_k != 0) ---
    ax.text(x_in - 0.15, 0, r"$x[n]$", ha="right", va="center", fontsize=11, fontweight="bold")
    if N_eff == 0:
        _draw_arrow(ax, x_in, 0, x_mid, 0)
    else:
        _draw_arrow(ax, x_in, 0, x_add_a - r, 0)
        ax.plot([x_add_a + r, x_mid], [0, 0], color="black", lw=1.3, zorder=2)
        _draw_feedback_branches(ax, x_mid, x_add_a, a, active_a, dy=dy, r=r)

    # --- 2. Trục bộ trễ dùng chung ở giữa ---
    tap_rows = {0} | set(active_a) | set(active_b)
    _draw_delay_chain(ax, x_mid, K_eff, dy=dy, delay_label=delay_label, tap_rows=tap_rows)

    # --- 3. Nhánh truyền thẳng bên phải (b_k != 0) & đầu ra y[n] ---
    if active_b == [0]:
        _draw_gain_branch(ax, x_mid, x_out, 0, _fmt_num(b[0]), to_adder=False)
        _draw_arrow(ax, x_mid + 0.5 * (x_out - x_mid), 0, x_out, 0)
    else:
        x_start_out = _draw_feedforward_branches(ax, x_mid, x_add_b, b, active_b, dy=dy, r=r)
        _draw_arrow(ax, x_start_out, 0, x_out, 0)

    ax.text(x_out + 0.15, 0, r"$y[n]$", ha="left", va="center", fontsize=11, fontweight="bold")

    max_order = max(K_eff, 1)
    ax.set_xlim(-1.0, x_out + 1.1)
    ax.set_ylim(-max_order * dy - 0.8, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Dạng trực tiếp II ({K_eff} bộ trễ — tối ưu)", fontsize=12, fontweight="bold")


def print_resource_summary(b, a, tol=1e-12):
    """In bảng thống kê tài nguyên thực tế (đã loại bỏ các nhánh hệ số = 0)."""
    active_b = [k for k in range(len(b)) if abs(b[k]) > tol]
    active_a = [k for k in range(1, len(a)) if abs(a[k]) > tol]
    M_eff = active_b[-1] if active_b else 0
    N_eff = active_a[-1] if active_a else 0

    delays_df1 = M_eff + N_eff
    delays_df2 = max(M_eff, N_eff)
    saved = delays_df1 - delays_df2
    multipliers = len(active_b) + len(active_a)
    adders = max(len(active_b) - 1, 0) + len(active_a)

    print(f"  Bậc hiệu dụng tử số M = {M_eff}, bậc hiệu dụng mẫu số N = {N_eff}")
    print("  +-----------------------+------------------+-------------------+")
    print("  | Phần tử phần cứng     | Dạng trực tiếp I | Dạng trực tiếp II |")
    print("  +-----------------------+------------------+-------------------+")
    print(f"  | Bộ trễ (z^-1 / D)     | {delays_df1:^16d} | {delays_df2:^17d} |")
    print(f"  | Bộ nhân khác 0        | {multipliers:^16d} | {multipliers:^17d} |")
    print(f"  | Bộ cộng thực tế       | {adders:^16d} | {adders:^17d} |")
    print("  +-----------------------+------------------+-------------------+")
    print(f"  => Tiết kiệm được: {saved} bộ trễ (ô nhớ) khi chuyển sang Dạng trực tiếp II.")


def analyze_stage4(b_in, a_in, name="Hệ thống", delay_label=r"$z^{-1}$"):
    print("=" * 64)
    print(f"GIAI ĐOẠN 4 — HIỆN THỰC HÓA SƠ ĐỒ KHỐI: {name}")
    b, a = normalize_coefficients(b_in, a_in)
    print_resource_summary(b, a)

    max_order = max(len(b) - 1, len(a) - 1, 1)
    fig_h = max(4.2, 1.5 * max_order + 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(14, fig_h))
    fig.suptitle(f"Sơ đồ hiện thực hóa: {name}", fontsize=13, fontweight="bold")

    draw_direct_form_1(axes[0], b, a, delay_label=delay_label)
    draw_direct_form_2(axes[1], b, a, delay_label=delay_label)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Kiểm thử hệ có hệ số khuyết = 0: y[n] + 0.25y[n-2] = 2x[n] - x[n-2]
    analyze_stage4([2, 0, -1], [1, 0, 0.25], name="Hệ khuyết bậc giữa (b1=0, a1=0)")