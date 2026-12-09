import os
import re
import matplotlib.pyplot as plt
import sympy as sp
from stage1_transfer_function import normalize_coefficients, build_transfer_function
from stage2_stability_zplane import analyze_stage2
from stage3_time_domain import analyze_stage3
from stage4_realization import analyze_stage4

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def parse_coefficients(prompt_text):
    """Đọc chuỗi số cách nhau bởi dấu cách hoặc dấu phẩy thành list float."""
    raw = input(prompt_text).strip().replace(",", " ")
    if not raw:
        raise ValueError("Không được để trống hệ số.")
    return [float(x) for x in raw.split()]


def _safe_folder_name(text):
    """Chuyển chuỗi thành tên thư mục hợp lệ trên Windows/macOS."""
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text).strip("._ ")
    return slug or "system"


def _auto_folder_name(b_in, a_in):
    """Tự tạo tên thư mục từ hệ số b, a nếu người dùng không đặt tên."""
    b_str = "_".join(f"{x:g}" for x in b_in)
    a_str = "_".join(f"{x:g}" for x in a_in)
    return _safe_folder_name(f"b_{b_str}__a_{a_str}")


def run_full_pipeline(
    b_in,
    a_in,
    name="He_thong_LTI",
    folder_name=None,
    num_samples=25,
    delay_label=r"$z^{-1}$",
    save_png=True,
    show_windows=True,
):
    """Chạy tuần tự 4 giai đoạn và lưu ảnh PNG vào thư mục riêng cho từng phương trình."""
    print("\n" + "#" * 66)
    print(f"BẮT ĐẦU PHÂN TÍCH TOÀN DIỆN: {name}")
    print("#" * 66)

    sub_folder = _safe_folder_name(folder_name) if folder_name else _auto_folder_name(b_in, a_in)
    case_dir = os.path.join(OUTPUT_DIR, sub_folder)
    if save_png:
        os.makedirs(case_dir, exist_ok=True)

    suffixes = ["01_zplane", "02_time_response", "03_realization"]
    saved_files = []
    fig_idx = 0

    orig_show = plt.show

    def hooked_show(*args, **kwargs):
        nonlocal fig_idx
        fig = plt.gcf()
        if save_png:
            suffix = suffixes[fig_idx] if fig_idx < len(suffixes) else f"fig_{fig_idx + 1}"
            filepath = os.path.join(case_dir, f"{suffix}.png")
            fig.savefig(filepath, dpi=300, bbox_inches="tight", facecolor="white")
            saved_files.append(filepath)
        fig_idx += 1

        if show_windows:
            orig_show(*args, **kwargs)
        else:
            plt.close(fig)

    plt.show = hooked_show
    try:
        # --- GIAI ĐOẠN 1: Chuẩn hóa & Hàm truyền đạt H(z) ---
        b, a = normalize_coefficients(b_in, a_in)
        H_zinv, H_z = build_transfer_function(b, a)

        print("\n[GIAI ĐOẠN 1] HÀM TRUYỀN ĐẠT H(z)")
        print(f"  Hệ số sau chuẩn hóa: b = {b}, a = {a}")
        print("  H(z) theo z^(-1):")
        sp.pprint(H_zinv)
        print("  H(z) theo z:")
        sp.pprint(H_z)

        # --- GIAI ĐOẠN 2: Tiêu chuẩn Jury & Mặt phẳng Z ---
        print("\n[GIAI ĐOẠN 2] KIỂM ĐỊNH ỔN ĐỊNH JURY & BIỂU ĐỒ CỰC - KHÔNG")
        analyze_stage2(b, a, name=name)

        # --- GIAI ĐOẠN 3: Biến đổi Z ngược & Đáp ứng miền thời gian ---
        print("\n[GIAI ĐOẠN 3] BIẾN ĐỔI Z NGƯỢC — h[n] VÀ s[n]")
        analyze_stage3(b, a, num_samples=num_samples, name=name)

        # --- GIAI ĐOẠN 4: Hiện thực hóa Dạng trực tiếp I & II ---
        print("\n[GIAI ĐOẠN 4] SƠ ĐỒ KHỐI DẠNG TRỰC TIẾP I & II")
        analyze_stage4(b, a, name=name, delay_label=delay_label)
    finally:
        plt.show = orig_show

    if saved_files:
        print(f"\n[ĐÃ LƯU ẢNH VÀO THƯ MỤC]: {case_dir}")
        for path in saved_files:
            print(f"  -> {os.path.basename(path)}")
    print("\n>>> ĐÃ HOÀN TẤT PHÂN TÍCH 4 GIAI ĐOẠN! <<<\n")


def main():
    presets = {
        "1": ("case1_bac1_ondinh", "Hệ bậc 1 ổn định (Bài tập 5 Chương 2)", [1, 1], [1, -0.5]),
        "2": ("case2_bac2_cucthuc", "Hệ bậc 2 cực thực ổn định", [1, -1], [1, -0.9, 0.2]),
        "3": ("case3_bac2_cucphuc", "Hệ bậc 2 dao động tắt dần (cực phức)", [1], [1, -0.8, 0.64]),
        "4": ("case4_bac3_khongondinh", "Hệ bậc 3 không ổn định", [1, 0.5], [1, -0.5, 1.2, -0.6]),
        "5": ("case5_baclech_M2_N1", "Hệ bậc lệch M=2, N=1 (Ví dụ Hình 2.17)", [5, -2, 4], [1, -3]),
    }

    while True:
        print("=" * 64)
        print("CÔNG CỤ PHÂN TÍCH & HIỆN THỰC HÓA HỆ THỐNG LTI RỜI RẠC")
        print("=" * 64)
        print("Chọn kịch bản (mỗi phương trình lưu vào 1 thư mục riêng trong outputs/):")
        for key, (_, desc, b_val, a_val) in presets.items():
            print(f"  {key}. {desc}  |  b={b_val}, a={a_val}")
        print("  6. Tự nhập hệ số b và a từ bàn phím")
        print("  7. Xuất nhanh TẤT CẢ 5 kịch bản mẫu vào 5 thư mục riêng")
        print("  0. Thoát chương trình")

        choice = input("\nNhập lựa chọn của bạn (0-7): ").strip()

        if choice == "0":
            print("Đã thoát chương trình.")
            break
        elif choice in presets:
            folder, name, b_in, a_in = presets[choice]
            run_full_pipeline(b_in, a_in, name=name, folder_name=folder, save_png=True, show_windows=True)
        elif choice == "6":
            try:
                print("\nPhương trình sai phân: a[0]y[n] + a[1]y[n-1] + ... = b[0]x[n] + b[1]x[n-1] + ...")
                b_in = parse_coefficients("  Nhập mảng b (ví dụ: 2 0 -1): ")
                a_in = parse_coefficients("  Nhập mảng a (ví dụ: 1 -0.5 0.06): ")
                n_str = input("  Số mẫu n cần vẽ h[n], s[n] (Enter để dùng 25): ").strip()
                folder = input("  Tên thư mục lưu (Enter để tự đặt theo hệ số b, a): ").strip() or None
                num_samples = int(n_str) if n_str else 25
                run_full_pipeline(
                    b_in,
                    a_in,
                    name=f"Hệ thống tự nhập ({folder or _auto_folder_name(b_in, a_in)})",
                    folder_name=folder,
                    num_samples=num_samples,
                    save_png=True,
                    show_windows=True,
                )
            except Exception as err:
                print(f"\n[Lỗi nhập liệu]: {err}\n")
        elif choice == "7":
            print("\nĐang xuất hàng loạt 5 kịch bản mẫu vào 5 thư mục riêng...")
            for folder, name, b_in, a_in in presets.values():
                run_full_pipeline(b_in, a_in, name=name, folder_name=folder, save_png=True, show_windows=False)
            print(f"Hoàn tất! Kiểm tra các thư mục con bên trong: {OUTPUT_DIR}\n")
        else:
            print("\nLựa chọn không hợp lệ, vui lòng nhập số từ 0 đến 7.\n")


if __name__ == "__main__":
    main()