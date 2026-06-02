import numpy as np
import matplotlib.pyplot as plt


# CLASS K-MEANS

class KMeans:
    """
    K-Means Clustering dùng thuật toán EM.

    Tham số:
        K        : số cụm cần tìm
        max_iter : số vòng lặp tối đa
        tol      : ngưỡng hội tụ (dừng khi centroid dịch chuyển < tol)
        n_init   : số lần chạy với khởi tạo ngẫu nhiên khác nhau
    """

    def __init__(self, K=3, max_iter=300, tol=1e-4, n_init=10):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init

    # KHỞI TẠO

    def _init_centroids(self, X):
        """Khởi tạo centroid bằng cách chọn ngẫu nhiên K điểm từ dữ liệu."""
        indices = np.random.choice(len(X), self.K, replace=False)
        return X[indices].copy()

    # E-STEP

    def _e_step(self, X, centroids):
        """
        E-step: Gán mỗi điểm x_n vào cluster gần nhất.

        r_{nk} = 1  nếu k = argmin_i ||x_n - μ_i||²
                 0  ngược lại

        Trả về:
            labels: (N,) — nhãn cluster của từng điểm
        """
        # Tính khoảng cách bình phương: (N, K)
        dists = np.linalg.norm(
            X[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2
        ) ** 2
        return np.argmin(dists, axis=1)

    # M-STEP

    def _m_step(self, X, labels):
        """
        M-step: Cập nhật centroid = trung bình các điểm trong cluster.

        μ_k = (Σ_n r_{nk} x_n) / (Σ_n r_{nk})

        Trả về:
            centroids: (K, D) — centroid mới
        """
        centroids = np.zeros((self.K, X.shape[1]))
        for k in range(self.K):
            mask = labels == k
            if mask.sum() > 0:
                centroids[k] = X[mask].mean(axis=0)
            else:
                # Cluster rỗng: chọn lại ngẫu nhiên
                centroids[k] = X[np.random.randint(len(X))]
        return centroids

    # INERTIA

    def _compute_inertia(self, X, labels, centroids):
        """
        Tính hàm mục tiêu:
        J = Σ_n Σ_k r_{nk} ||x_n - μ_k||²
        """
        inertia = 0.0
        for k in range(self.K):
            mask = labels == k
            if mask.sum() > 0:
                inertia += np.sum(
                    np.linalg.norm(X[mask] - centroids[k], axis=1) ** 2
                )
        return inertia

    # MỘT LẦN CHẠY EM

    def _fit_once(self, X):
        """Chạy K-Means một lần với khởi tạo ngẫu nhiên."""
        centroids = self._init_centroids(X)

        for _ in range(self.max_iter):
            labels = self._e_step(X, centroids)
            new_centroids = self._m_step(X, labels)

            # Kiểm tra hội tụ
            if np.linalg.norm(new_centroids - centroids) < self.tol:
                centroids = new_centroids
                break
            centroids = new_centroids

        inertia = self._compute_inertia(X, labels, centroids)
        return labels, centroids, inertia

    # FIT

    def fit(self, X):
        """
        Chạy K-Means n_init lần, giữ kết quả có inertia nhỏ nhất.

        Sau khi fit:
            self.labels_    : nhãn cluster của từng điểm
            self.centroids_ : centroid tốt nhất
            self.inertia_   : giá trị J tốt nhất
            self.all_inertias: list inertia của mỗi lần chạy
        """
        best_labels, best_centroids, best_inertia = None, None, np.inf
        self.all_inertias = []

        for _ in range(self.n_init):
            labels, centroids, inertia = self._fit_once(X)
            self.all_inertias.append(inertia)
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels
                best_centroids = centroids

        self.labels_ = best_labels
        self.centroids_ = best_centroids
        self.inertia_ = best_inertia
        return self

    # PLOT

    def plot(self, X, ax=None, title='K-Means Result'):
        """Vẽ kết quả phân cụm lên axes cho trước (hoặc tạo mới)."""
        COLORS = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
        MARKERS = ['o', 's', '^', 'D', 'v']

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5))

        for k in range(self.K):
            mask = self.labels_ == k
            ax.scatter(X[mask, 0], X[mask, 1],
                       c=COLORS[k % len(COLORS)],
                       marker=MARKERS[k % len(MARKERS)],
                       alpha=0.4, s=15, label=f'Cluster {k+1}')

        ax.scatter(self.centroids_[:, 0], self.centroids_[:, 1],
                   c='black', marker='*', s=220, zorder=5, label='Centroids')

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        return ax