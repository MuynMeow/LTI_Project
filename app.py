import io
import os
import re
import sys
from contextlib import redirect_stdout

import matplotlib
matplotlib.use("Agg")  # Tắt cửa sổ bật lên ngoài desktop để vẽ trực tiếp lên web
import matplotlib.pyplot as plt
import sympy as sp
import streamlit as st

# Đảm bảo luôn tìm thấy các file stage1–stage4 dù chạy từ thư mục nào
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from stage1_transfer_function import normalize_coefficients, build_transfer_function
from stage2_stability_zplane import analyze_stage2
from stage3_time_domain import analyze_stage3
from stage4_realization import analyze_stage4


def parse_coeffs(text):
    """Chuyển chuỗi số cách nhau bởi dấu cách hoặc dấu phẩy thành list float."""
    cleaned = text.strip().replace(",", " ")
    if not cleaned:
        raise ValueError("Không được để trống mảng hệ số.")
    return [float(x) for x in cleaned.split()]


def make_file_prefix(b_vals, a_vals):
    """Tạo tiền tố tên file ảnh gọn từ hệ số b, a."""
    b_str = "_".join(f"{x:g}" for x in b_vals)
    a_str = "_".join(f"{x:g}" for x in a_vals)
    raw = f"b_{b_str}__a_{a_str}"
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw).strip("._ ") or "lti"


def fig_to_png_bytes(fig, dpi=300):
    """Xuất đồ thị matplotlib thành dữ liệu ảnh PNG 300 DPI trong bộ nhớ."""
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    img_buf.seek(0)
    return img_buf.getvalue()


def run_and_capture(func, *args, **kwargs):
    """Chạy hàm analyze_stageX, thu toàn bộ kết quả chữ và danh sách ảnh PNG (bytes)."""
    png_images = []
    orig_show = plt.show

    def _capture_show(*_args, **_kwargs):
        fig = plt.gcf()
        png_images.append(fig_to_png_bytes(fig, dpi=300))
        plt.close(fig)

    plt.show = _capture_show
    text_buf = io.StringIO()
    try:
        with redirect_stdout(text_buf):
            func(*args, **kwargs)
    finally:
        plt.show = orig_show

    return text_buf.getvalue(), png_images


def render_images_with_download(images, base_filename, button_label, key_prefix):
    """Hiển thị từng ảnh kèm nút tải PNG ngay bên dưới."""
    for idx, img_bytes in enumerate(images, start=1):
        suffix = "" if len(images) == 1 else f"_{idx}"
        filename = f"{base_filename}{suffix}.png"
        st.image(img_bytes)
        st.download_button(
            label=f"⬇️ {button_label} ({filename})",
            data=img_bytes,
            file_name=filename,
            mime="image/png",
            key=f"{key_prefix}_{idx}",
        )


st.set_page_config(
    page_title="Phân tích Hệ thống LTI Rời rạc",
    layout="wide",
)

st.title("Công cụ Phân tích & Hiện thực hóa Hệ thống LTI Rời rạc")
st.caption("Phương trình sai phân chuẩn: a[0]y[n] + a[1]y[n-1] + ... = b[0]x[n] + b[1]x[n-1] + ...")

# --- Thanh bên (Sidebar) để nhập dữ liệu ---
PRESETS = {
    "Tự nhập hệ số": ("1 1", "1 -0.5"),
    "Hệ bậc 1 ổn định (BT5 Chương 2)": ("1 1", "1 -0.5"),
    "Hệ bậc 2 cực thực ổn định": ("1 -1", "1 -0.9 0.2"),
    "Hệ bậc 2 dao động tắt dần (cực phức)": ("1", "1 -0.8 0.64"),
    "Hệ bậc 3 không ổn định": ("1 0.5", "1 -0.5 1.2 -0.6"),
    "Hệ bậc lệch M=2, N=1 (Hình 2.17)": ("5 -2 4", "1 -3"),
}

with st.sidebar:
    st.header("Thiết lập hệ thống")
    preset_name = st.selectbox("Chọn ví dụ mẫu hoặc tự nhập:", list(PRESETS.keys()))
    default_b, default_a = PRESETS[preset_name]

    b_str = st.text_input("Mảng hệ số b (vế x[n]):", value=default_b)
    a_str = st.text_input("Mảng hệ số a (vế y[n]):", value=default_a)
    num_samples = st.slider("Số mẫu n vẽ h[n], s[n]:", min_value=10, max_value=60, value=25)
    delay_choice = st.radio("Ký hiệu khối trễ:", [r"$z^{-1}$", "D"], horizontal=True)
    run_btn = st.button("Chạy phân tích", type="primary", use_container_width=True)

# --- Tính toán và lưu vào session_state khi bấm nút ---
if run_btn:
    try:
        b_in = parse_coeffs(b_str)
        a_in = parse_coeffs(a_str)
        b, a = normalize_coefficients(b_in, a_in)
        H_zinv, H_z = build_transfer_function(b, a)

        out2, imgs2 = run_and_capture(analyze_stage2, b, a, name=preset_name)
        out3, imgs3 = run_and_capture(
            analyze_stage3, b, a, num_samples=num_samples, name=preset_name
        )
        out4, imgs4 = run_and_capture(
            analyze_stage4, b, a, name=preset_name, delay_label=delay_choice
        )

        st.session_state["lti_results"] = {
            "prefix": make_file_prefix(b_in, a_in),
            "b": b.tolist(),
            "a": a.tolist(),
            "H_zinv_latex": sp.latex(H_zinv),
            "H_z_latex": sp.latex(H_z),
            "out2": out2,
            "imgs2": imgs2,
            "out3": out3,
            "imgs3": imgs3,
            "out4": out4,
            "imgs4": imgs4,
        }
    except Exception as err:
        st.session_state.pop("lti_results", None)
        st.error(f"Lỗi dữ liệu hoặc tính toán: {err}")

# --- Hiển thị kết quả và nút tải PNG ---
res = st.session_state.get("lti_results")
if res:
    prefix = res["prefix"]
    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Hàm truyền H(z)",
        "2. Ổn định Jury & Mặt phẳng Z",
        "3. Đáp ứng h[n], s[n]",
        "4. Sơ đồ khối (DF-I & DF-II)",
    ])

    with tab1:
        st.subheader("Hệ số sau chuẩn hóa (a[0] = 1)")
        st.write(f"**b** = `{res['b']}`")
        st.write(f"**a** = `{res['a']}`")
        st.subheader("Hàm truyền đạt H(z)")
        st.markdown("Theo lũy thừa âm $z^{-1}$:")
        st.latex(r"H(z) = " + res["H_zinv_latex"])
        st.markdown("Rút gọn theo lũy thừa dương của $z$:")
        st.latex(r"H(z) = " + res["H_z_latex"])

    with tab2:
        st.code(res["out2"], language="text")
        render_images_with_download(
            res["imgs2"],
            base_filename=f"{prefix}_01_zplane",
            button_label="Tải ảnh Mặt phẳng Z (PNG)",
            key_prefix="dl_zplane",
        )

    with tab3:
        st.code(res["out3"], language="text")
        render_images_with_download(
            res["imgs3"],
            base_filename=f"{prefix}_02_time_response",
            button_label="Tải ảnh Đáp ứng h[n] & s[n] (PNG)",
            key_prefix="dl_time",
        )

    with tab4:
        st.code(res["out4"], language="text")
        render_images_with_download(
            res["imgs4"],
            base_filename=f"{prefix}_03_realization",
            button_label="Tải ảnh Sơ đồ khối DF-I & DF-II (PNG)",
            key_prefix="dl_realization",
        )
else:
    st.info("Nhập mảng hệ số b, a ở cột bên trái rồi bấm **Chạy phân tích** để xem kết quả.")