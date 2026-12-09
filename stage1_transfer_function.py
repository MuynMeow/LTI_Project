import numpy as np
import sympy as sp


def normalize_coefficients(b, a):
    """Kiểm tra hợp lệ và chuẩn hóa hệ số sao cho a[0] = 1."""
    b = np.array(b, dtype=float)
    a = np.array(a, dtype=float)

    if len(b) == 0 or len(a) == 0:
        raise ValueError("Mảng hệ số b và a không được để trống.")
    if a[0] == 0:
        raise ValueError("Hệ số a[0] phải khác 0 để hệ thống nhân quả hợp lệ.")

    # Chuẩn hóa cả hai mảng bằng cách chia cho a[0]
    b_norm = b / a[0]
    a_norm = a / a[0]
    return b_norm, a_norm


def build_transfer_function(b, a):
    """Tạo biểu thức hàm truyền đạt H(z) theo z^-1 và theo z."""
    z = sp.Symbol("z")
    z_inv = sp.Symbol("z^(-1)")

    # Biểu diễn theo lũy thừa âm z^-k: H(z) = sum(b_k * z^-k) / sum(a_k * z^-k)
    B_zinv = sum(sp.nsimplify(coef) * (z_inv**k) for k, coef in enumerate(b))
    A_zinv = sum(sp.nsimplify(coef) * (z_inv**k) for k, coef in enumerate(a))
    H_zinv = B_zinv / A_zinv

    # Biểu diễn rút gọn theo lũy thừa dương của z
    B_z = sum(sp.nsimplify(coef) * (z ** (-k)) for k, coef in enumerate(b))
    A_z = sum(sp.nsimplify(coef) * (z ** (-k)) for k, coef in enumerate(a))
    H_z = sp.simplify(B_z / A_z)

    return H_zinv, H_z


if __name__ == "__main__":
    # Ví dụ kiểm thử: y[n] - 0.5y[n-1] = x[n] + x[n-1]
    b_input = [1, 1]
    a_input = [1, -0.5]

    b_norm, a_norm = normalize_coefficients(b_input, a_input)
    H_zinv, H_z = build_transfer_function(b_norm, a_norm)

    print("Hệ số sau chuẩn hóa:")
    print(f"  b = {b_norm}")
    print(f"  a = {a_norm}")
    print("\nHàm truyền đạt H(z) theo z^(-1):")
    sp.pprint(H_zinv)
    print("\nHàm truyền đạt H(z) theo z:")
    sp.pprint(H_z)