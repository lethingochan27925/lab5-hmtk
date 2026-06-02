"""
gmm.py
------
Cài đặt Gaussian Mixture Model (GMM) bằng NumPy thuần.
Sử dụng phương pháp EM (Expectation-Maximization).
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# CLASS GMM

class GMM:
    """
    Gaussian Mixture Model dùng thuật toán EM.

    Tham số:
        K        : số component Gaussian
        max_iter : số vòng lặp tối đa
        tol      : ngưỡng hội tụ (dừng khi |Δ log-likelihood| < tol)
        reg      : regularization thêm vào Σ để tránh singular matrix
    """

    def __init__(self, K=3, max_iter=100, tol=1e-4, reg=1e-6):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.reg = reg

    # ----------------------------------------------------------
    # KHỞI TẠO
    # ----------------------------------------------------------

    def _init_params(self, X):
        """
        Khởi tạo tham số:
            π_k = 1/K (đều nhau)
            μ_k = K điểm ngẫu nhiên từ dữ liệu
            Σ_k = ma trận đơn vị
        """
        N, D = X.shape
        self.pi = np.ones(self.K) / self.K
        indices = np.random.choice(N, self.K, replace=False)
        self.mu = X[indices].copy().astype(float)
        self.Sigma = np.array([np.eye(D)] * self.K, dtype=float)

    # ----------------------------------------------------------
    # MẬT ĐỘ XÁC SUẤT GAUSSIAN
    # ----------------------------------------------------------

    def _gaussian_pdf(self, X, mu, Sigma):
        """
        Tính mật độ xác suất Gaussian đa chiều:

        N(x | μ, Σ) = 1 / ((2π)^(D/2) |Σ|^(1/2))
                      * exp(-1/2 * (x-μ)ᵀ Σ⁻¹ (x-μ))

        Trả về: (N,) — giá trị pdf tại từng điểm
        """
        D = X.shape[1]
        Sigma_reg = Sigma + self.reg * np.eye(D)

        try:
            det = np.linalg.det(Sigma_reg)
            inv = np.linalg.inv(Sigma_reg)
        except np.linalg.LinAlgError:
            det = 1.0
            inv = np.eye(D)

        if det <= 0:
            det = self.reg

        coef = 1.0 / (np.power(2 * np.pi, D / 2) * np.sqrt(det))
        diff = X - mu                                    # (N, D)
        exponent = -0.5 * np.sum(diff @ inv * diff, axis=1)  # (N,)
        return coef * np.exp(np.clip(exponent, -500, 0))

    # ----------------------------------------------------------
    # E-STEP
    # ----------------------------------------------------------

    def _e_step(self, X):
        """
        E-step: Tính responsibility γ_k(x_n).

        γ_k(x_n) = p(k | x_n)
                 = π_k N(x_n | μ_k, Σ_k) / Σ_m π_m N(x_n | μ_m, Σ_m)

        Trả về:
            gamma: (N, K) — trách nhiệm của từng component với từng điểm
        """
        N = X.shape[0]
        gamma = np.zeros((N, self.K))

        for k in range(self.K):
            gamma[:, k] = self.pi[k] * self._gaussian_pdf(X, self.mu[k], self.Sigma[k])

        # Chuẩn hóa theo hàng
        row_sums = gamma.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1e-300, row_sums)
        gamma /= row_sums
        return gamma

    # ----------------------------------------------------------
    # M-STEP
    # ----------------------------------------------------------

    def _m_step(self, X, gamma):
        """
        M-step: Cập nhật tham số π, μ, Σ.

        N_k  = Σ_n γ_k(x_n)
        μ_k  = (1/N_k) Σ_n γ_k(x_n) x_n
        Σ_k  = (1/N_k) Σ_n γ_k(x_n) (x_n - μ_k)(x_n - μ_k)ᵀ
        π_k  = N_k / N
        """
        N, D = X.shape
        N_k = gamma.sum(axis=0)                         # (K,)
        N_k = np.where(N_k < 1e-10, 1e-10, N_k)

        for k in range(self.K):
            # Cập nhật mean
            self.mu[k] = (gamma[:, k] @ X) / N_k[k]

            # Cập nhật covariance
            diff = X - self.mu[k]                       # (N, D)
            self.Sigma[k] = (gamma[:, k] * diff.T) @ diff / N_k[k]
            self.Sigma[k] += self.reg * np.eye(D)       # regularization

        # Cập nhật mixing coefficients
        self.pi = N_k / N

    # ----------------------------------------------------------
    # LOG-LIKELIHOOD
    # ----------------------------------------------------------

    def _log_likelihood(self, X):
        """
        Tính log-likelihood:
        ln p(X | π, μ, Σ) = Σ_n ln [Σ_k π_k N(x_n | μ_k, Σ_k)]
        """
        total = np.zeros(X.shape[0])
        for k in range(self.K):
            total += self.pi[k] * self._gaussian_pdf(X, self.mu[k], self.Sigma[k])
        total = np.where(total <= 0, 1e-300, total)
        return np.sum(np.log(total))

    # ----------------------------------------------------------
    # FIT
    # ----------------------------------------------------------

    def fit(self, X, verbose=True):
        """
        Huấn luyện GMM bằng EM cho đến khi hội tụ.

        Sau khi fit:
            self.labels_         : nhãn component của từng điểm
            self.gamma_          : responsibility matrix (N, K)
            self.log_likelihoods : list log-likelihood qua các iter
        """
        self._init_params(X)
        self.log_likelihoods = []
        prev_ll = -np.inf

        for iteration in range(self.max_iter):
            gamma = self._e_step(X)
            self._m_step(X, gamma)
            ll = self._log_likelihood(X)
            self.log_likelihoods.append(ll)

            if verbose and iteration % 10 == 0:
                print(f"  Iter {iteration:3d}: log-likelihood = {ll:.4f}")

            if abs(ll - prev_ll) < self.tol:
                if verbose:
                    print(f"  Hội tụ tại iter {iteration}.")
                break
            prev_ll = ll

        self.labels_ = np.argmax(gamma, axis=1)
        self.gamma_ = gamma
        return self

    def predict(self, X):
        """Dự đoán nhãn và responsibility cho dữ liệu mới."""
        gamma = self._e_step(X)
        return np.argmax(gamma, axis=1), gamma

    # ----------------------------------------------------------
    # PLOT
    # ----------------------------------------------------------

    def plot(self, X, ax=None, title='GMM Result'):
        """Vẽ kết quả phân cụm GMM."""
        COLORS = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5))

        for k in range(self.K):
            mask = self.labels_ == k
            ax.scatter(X[mask, 0], X[mask, 1],
                       c=COLORS[k % len(COLORS)],
                       alpha=0.4, s=15, label=f'Component {k+1}')

        ax.scatter(self.mu[:, 0], self.mu[:, 1],
                   c='black', marker='*', s=220, zorder=5, label='Means μ')

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        return ax

    def plot_log_likelihood(self, ax=None, title='Log-likelihood'):
        """Vẽ đường cong log-likelihood qua các vòng lặp EM."""
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))

        ax.plot(self.log_likelihoods, color='#E74C3C', linewidth=2)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Log-likelihood')
        ax.grid(True, alpha=0.3)
        return ax


# HÀM HỖ TRỢ: TÁCH BACKGROUND ẢNH

def segment_image(image_path, K=3, output_path=None, verbose=True):
    """
    Dùng GMM để phân vùng ảnh (tách foreground/background).

    Mỗi pixel RGB được coi là 1 điểm 3 chiều.
    Component có giá trị G (green) cao nhất → background (nền cỏ).

    Tham số:
        image_path  : đường dẫn ảnh đầu vào
        K           : số component GMM
        output_path : nếu có, lưu ảnh foreground ra đây
        verbose     : in log-likelihood trong quá trình huấn luyện

    Trả về:
        img_arr     : ảnh gốc (H, W, 3)
        img_fg      : ảnh foreground (background → trắng)
        mask_fg     : boolean mask foreground (H, W)
        gmm         : object GMM đã fit
        bg_comp     : index component background
    """
    img = Image.open(image_path)
    img_arr = np.array(img, dtype=np.float64)
    H, W, _ = img_arr.shape

    pixels = img_arr.reshape(-1, 3) / 255.0

    if verbose:
        print(f"Ảnh: {H}x{W} = {H*W} pixel")
        print(f"Huấn luyện GMM (K={K})...")

    np.random.seed(42)
    gmm = GMM(K=K, max_iter=100, tol=1e-3, reg=1e-4)
    gmm.fit(pixels, verbose=verbose)

    labels, gamma = gmm.predict(pixels)
    labels_img = labels.reshape(H, W)

    # Component background: nền cỏ xanh
    # Dùng tỷ lệ G/(R+G+B) để đo "độ xanh lá" thay vì G thô
    # → tránh nhầm màu sáng (R+G+B đều cao) với màu xanh thật
    greenness = []
    for k in range(K):
        r, g, b = gmm.mu[k]
        total = r + g + b + 1e-8
        greenness.append(g / total)
    bg_comp = int(np.argmax(greenness))

    mask_fg = (labels_img != bg_comp)
    img_fg = img_arr.copy()
    img_fg[~mask_fg] = 255  # Tô trắng background

    if output_path:
        Image.fromarray(img_fg.astype(np.uint8)).save(output_path)
        if verbose:
            print(f"Đã lưu foreground: {output_path}")

    return img_arr, img_fg, mask_fg, gmm, bg_comp, gamma.reshape(H, W, K)