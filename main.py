
import numpy as np
import matplotlib.pyplot as plt

from kmeans import KMeans
from gmm import GMM, segment_image

# CẤU HÌNH

COLORS = ['#E74C3C', '#3498DB', '#2ECC71']
COW_IMAGE = 'cow.jpg'          # Đặt ảnh cùng thư mục với main.py
OUTPUT_DIR = 'outputs/'

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)


# TIỆN ÍCH

def plot_raw_data(ax, clusters, labels):
    """Vẽ dữ liệu gốc với nhãn thật."""
    for k, (data, color, lbl) in enumerate(zip(clusters, COLORS, labels)):
        ax.scatter(data[:, 0], data[:, 1], c=color, alpha=0.4,
                   s=15, label=lbl)
    ax.set_title('Dữ liệu gốc (nhãn thật)', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_xlabel('x₁'); ax.set_ylabel('x₂')
    ax.grid(True, alpha=0.3)

def section(title):
    print('\n' + '=' * 60)
    print(title)
    print('=' * 60)


# K-MEANS ASSIGNMENT 1
# Dữ liệu cân bằng — nhận xét khởi tạo ngẫu nhiên

def kmeans_assignment1():
    section('K-MEANS ASSIGNMENT 1: Dữ liệu cân bằng (200/200/200)')

    np.random.seed(42)
    Sigma = np.eye(2)
    X1 = np.random.multivariate_normal([2, 2], Sigma, 200)
    X2 = np.random.multivariate_normal([8, 3], Sigma, 200)
    X3 = np.random.multivariate_normal([3, 6], Sigma, 200)
    X  = np.vstack([X1, X2, X3])

    # Chạy K-Means tốt nhất (n_init=10)
    np.random.seed(0)
    km = KMeans(K=3, n_init=10)
    km.fit(X)

    # Chạy 20 lần riêng để quan sát biến động inertia
    np.random.seed(99)
    km_multi = KMeans(K=3, n_init=20)
    km_multi.fit(X)

    # Vẽ
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('K-Means Assignment 1: Dữ liệu cân bằng',
                 fontsize=13, fontweight='bold')

    plot_raw_data(axes[0], [X1, X2, X3],
                  ['Cụm 1: N([2,2], I)', 'Cụm 2: N([8,3], I)', 'Cụm 3: N([3,6], I)'])

    km.plot(X, ax=axes[1],
            title=f'K-Means (n_init=10)\nInertia tốt nhất: {km.inertia_:.2f}')

    sorted_inertias = sorted(km_multi.all_inertias)
    axes[2].bar(range(1, 21), sorted_inertias, color='#3498DB', alpha=0.7)
    axes[2].axhline(min(sorted_inertias), color='red', linestyle='--',
                    label=f'Min: {min(sorted_inertias):.1f}')
    axes[2].set_title('Inertia qua 20 lần khởi tạo ngẫu nhiên',
                      fontsize=11, fontweight='bold')
    axes[2].set_xlabel('Lần chạy (sắp xếp tăng dần)')
    axes[2].set_ylabel('Inertia (J)')
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + 'kmeans_a1.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(' outputs/kmeans_a1.png')

    print("""
[NHẬN XÉT] Ảnh hưởng của khởi tạo centroid ngẫu nhiên:
- K-Means rất nhạy cảm với việc khởi tạo centroid ban đầu. Nếu các
  centroid ban đầu được chọn không tốt, thuật toán có thể hội tụ về
  nghiệm cục bộ (local minimum), cho ra inertia cao hơn nghiệm tối ưu.
- Biểu đồ inertia qua 20 lần chạy với các khởi tạo khác nhau cho thấy
  sự biến động đáng kể giữa các lần chạy.
- Để khắc phục, có thể chạy thuật toán nhiều lần (n_init) rồi chọn
  kết quả có inertia nhỏ nhất, hoặc sử dụng K-Means++ để khởi tạo
  centroid một cách thông minh hơn.
- Với dữ liệu cân bằng và các cụm tách biệt rõ ràng như bài này,
  K-Means vẫn cho kết quả tốt nếu được khởi tạo hợp lý.
""")


# K-MEANS ASSIGNMENT 2
# Dữ liệu mất cân bằng

def kmeans_assignment2():
    section('K-MEANS ASSIGNMENT 2: Dữ liệu mất cân bằng (1200/200/1000)')

    np.random.seed(42)
    Sigma = np.eye(2)
    X1 = np.random.multivariate_normal([2, 2], Sigma, 1200)
    X2 = np.random.multivariate_normal([8, 3], Sigma, 200)
    X3 = np.random.multivariate_normal([3, 6], Sigma, 1000)
    X  = np.vstack([X1, X2, X3])

    np.random.seed(0)
    km = KMeans(K=3, n_init=10)
    km.fit(X)

    counts = [int((km.labels_ == k).sum()) for k in range(3)]
    print(f'Số điểm mỗi cluster tìm được: {counts}')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('K-Means Assignment 2: Dữ liệu mất cân bằng',
                 fontsize=13, fontweight='bold')

    plot_raw_data(axes[0], [X1, X2, X3],
                  ['Cụm 1: n=1200', 'Cụm 2: n=200', 'Cụm 3: n=1000'])

    km.plot(X, ax=axes[1],
            title=f'K-Means (n_init=10)\nInertia: {km.inertia_:.2f}')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + 'kmeans_a2.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(' outputs/kmeans_a2.png')

    print("""
[NHẬN XÉT] Ảnh hưởng của kích thước cụm khác nhau:
- K-Means tối ưu hàm mục tiêu inertia mà không quan tâm đến số lượng
  điểm trong mỗi cụm. Do đó, các cụm có kích thước lớn sẽ kéo centroid
  về phía mình mạnh hơn, dễ lấn sang vùng của cụm nhỏ hơn.
- Cụm nhỏ (200 điểm) có nguy cơ bị "nuốt" vào cụm lớn hơn nếu chúng
  nằm gần nhau trong không gian.
- Trong bài này, cụm N([8,3]) tuy chỉ có 200 điểm nhưng tách biệt rõ
  về mặt không gian nên vẫn được nhận diện chính xác.
- Với trường hợp các cụm chồng lấp nhau, sự mất cân bằng kích thước
  sẽ ảnh hưởng nghiêm trọng hơn đến hiệu suất của K-Means. Khi đó,
  GMM với tham số mixing coefficient pi_k sẽ mô hình hóa tốt hơn.
""")


# K-MEANS ASSIGNMENT 3
# Covariance khác nhau (Σ₂ trải rộng)

def kmeans_assignment3():
    section('K-MEANS ASSIGNMENT 3: Covariance khác nhau')

    np.random.seed(42)
    Sigma1 = np.eye(2)
    Sigma2 = np.array([[10, 0], [0, 1]])   # Trải rộng theo trục x

    X1 = np.random.multivariate_normal([2, 2], Sigma1, 200)
    X2 = np.random.multivariate_normal([8, 3], Sigma1, 200)
    X3 = np.random.multivariate_normal([3, 6], Sigma2, 200)
    X  = np.vstack([X1, X2, X3])

    np.random.seed(0)
    km = KMeans(K=3, n_init=10)
    km.fit(X)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('K-Means Assignment 3: Covariance khác nhau',
                 fontsize=13, fontweight='bold')

    plot_raw_data(axes[0], [X1, X2, X3],
                  ['Cụm 1: N([2,2], Σ₁)', 'Cụm 2: N([8,3], Σ₁)',
                   'Cụm 3: N([3,6], Σ₂) — trải rộng'])

    km.plot(X, ax=axes[1],
            title=f'K-Means (n_init=10)\nInertia: {km.inertia_:.2f}')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + 'kmeans_a3.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(' outputs/kmeans_a3.png')

    print("""
[NHẬN XÉT] Ảnh hưởng của phân phối N([3,6], Sigma2) trải rộng:
- K-Means sử dụng khoảng cách Euclidean để phân cụm, nên ngầm giả định
  rằng các cụm có dạng hình cầu (isotropic) với phương sai đều theo
  mọi hướng.
- Khi Sigma2 = diag(10, 1), dữ liệu của cụm 3 trải dài theo trục x
  tạo thành hình elipse. K-Means không thể nhận biết hình dạng này vì
  nó chỉ đo khoảng cách tới centroid mà không xét đến hướng phân tán.
- Hậu quả là các điểm nằm ở rìa của cụm 3 theo trục x bị gán nhầm
  sang cụm 1 hoặc cụm 2 do khoảng cách Euclidean tới centroid của các
  cụm đó nhỏ hơn.
- GMM với ma trận covariance Sigma_k riêng biệt cho từng cụm có thể
  mô hình hóa chính xác hình dạng elipse này và cho kết quả tốt hơn.
""")


# GMM ASSIGNMENT 1
# Gaussian Mixture Model với EM

def gmm_assignment1():
    section('GMM ASSIGNMENT 1: Gaussian Mixture Model - EM')

    np.random.seed(42)
    Sigma = np.eye(2)
    X1 = np.random.multivariate_normal([2, 2], Sigma, 200)
    X2 = np.random.multivariate_normal([8, 3], Sigma, 200)
    X3 = np.random.multivariate_normal([3, 6], Sigma, 200)
    X  = np.vstack([X1, X2, X3])

    np.random.seed(0)
    gmm = GMM(K=3, max_iter=100, tol=1e-4)
    print('\nHuấn luyện GMM:')
    gmm.fit(X)

    print('\nKết quả:')
    for k in range(3):
        print(f'  Component {k+1}: π={gmm.pi[k]:.3f}, μ={gmm.mu[k].round(3)}')

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('GMM Assignment 1: Gaussian Mixture Model với EM',
                 fontsize=13, fontweight='bold')

    plot_raw_data(axes[0], [X1, X2, X3],
                  ['Cụm 1: N([2,2], I)', 'Cụm 2: N([8,3], I)', 'Cụm 3: N([3,6], I)'])

    gmm.plot(X, ax=axes[1], title='Kết quả GMM phân cụm')
    gmm.plot_log_likelihood(ax=axes[2], title='Log-likelihood qua các vòng lặp EM')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + 'gmm_a1.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(' outputs/gmm_a1.png')


# GMM ASSIGNMENT 2
# Tách background ảnh con bò

def gmm_assignment2():
    section('GMM ASSIGNMENT 2: Tách background ảnh con bò')

    img_arr, img_fg, mask_fg, gmm, bg_comp, gamma_map = segment_image(
        image_path=COW_IMAGE,
        K=3,
        output_path=OUTPUT_DIR + 'cow_foreground.png',
        verbose=True,
    )
    H, W, _ = img_arr.shape

    print(f'\nComponent background (nền cỏ): Component {bg_comp + 1}')
    print('Màu trung bình các component:')
    for k in range(3):
        mu255 = gmm.mu[k] * 255
        print(f'  Component {k+1}: R={mu255[0]:.1f} G={mu255[1]:.1f} B={mu255[2]:.1f}'
              f'  π={gmm.pi[k]:.3f}')

    # Vẽ tổng hợp
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle('GMM Assignment 2: Tách Background ảnh con bò',
                 fontsize=13, fontweight='bold')

    axes[0, 0].imshow(img_arr.astype(np.uint8))
    axes[0, 0].set_title('Ảnh gốc', fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    labels_img = np.argmax(gamma_map, axis=2)
    color_map = np.zeros((H, W, 3), dtype=np.uint8)
    palette = [[220, 80, 80], [80, 200, 80], [80, 80, 220]]
    for k in range(3):
        color_map[labels_img == k] = palette[k]
    axes[0, 1].imshow(color_map)
    axes[0, 1].set_title('Phân vùng GMM (3 component)',
                          fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    soft_mask = gamma_map[:, :, bg_comp]
    im = axes[0, 2].imshow(soft_mask, cmap='RdYlGn', vmin=0, vmax=1)
    axes[0, 2].set_title('Soft mask: P(background | pixel)',
                          fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im, ax=axes[0, 2], fraction=0.046)

    axes[1, 0].imshow(mask_fg, cmap='gray')
    axes[1, 0].set_title('Hard mask: Foreground (con bò)',
                          fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(img_fg.astype(np.uint8))
    axes[1, 1].set_title('Foreground — Background trắng',
                          fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')

    gmm.plot_log_likelihood(ax=axes[1, 2],
                             title='Log-likelihood qua các vòng lặp EM')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + 'gmm_a2_cow.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(' outputs/gmm_a2_cow.png')
    print(' outputs/cow_foreground.png')

    print("""
[NHẬN XÉT] GMM tách background ảnh:
- Mỗi pixel trong ảnh được biểu diễn bằng vector RGB 3 chiều và được
  coi là một điểm dữ liệu. GMM với K=3 component sẽ học 3 phân phối
  màu sắc tương ứng với nền cỏ xanh, lông trắng và lông đen của bò.
- Component có tỉ lệ G/(R+G+B) cao nhất được xác định là background
  (nền cỏ xanh) và các pixel thuộc component này sẽ bị loại bỏ.
- Ưu điểm của GMM so với K-Means là mỗi pixel được gán một xác suất
  thuộc mỗi component (soft assignment), cho phép tạo ra soft mask
  mịn và tự nhiên hơn.
- Hạn chế của phương pháp này là chỉ dựa vào màu sắc mà không xét
  đến vị trí không gian của pixel, dẫn đến có thể nhầm vùng cỏ nằm
  dưới bụng bò hoặc nhầm vùng lông trắng với nền sáng.
""")


# MAIN

if __name__ == '__main__':
    kmeans_assignment1()
    kmeans_assignment2()
    kmeans_assignment3()
    gmm_assignment1()
    gmm_assignment2()
    print('  Kết quả lưu trong thư mục: outputs/')