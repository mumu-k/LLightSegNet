import torch
import numpy as np
from hilbertcurve.hilbertcurve import HilbertCurve


def generate_hilbert_indices(order, dimensions):
    hilbert_curve = HilbertCurve(order, dimensions)
    num_points = 2 ** (order * dimensions)
    points = [hilbert_curve.point_from_distance(i) for i in range(num_points)]
    return points


def image_to_hilbert(image, hilbert_indices):
    B, C, H, W = image.shape
    hilbert_image = torch.zeros((B, C, H * W), dtype=image.dtype, device=image.device)

    for idx, (x, y) in enumerate(hilbert_indices):
        hilbert_image[:, :, idx] = image[:, :, x, y]

    return hilbert_image


def hilbert_to_image(hilbert_image, hilbert_indices, H, W):
    B, C, _ = hilbert_image.shape
    image = torch.zeros((B, C, H, W), dtype=hilbert_image.dtype, device=hilbert_image.device)

    for idx, (x, y) in enumerate(hilbert_indices):
        image[:, :, x, y] = hilbert_image[:, :, idx]

    return image


def hilbert_reduce(image, order):
    B, C, H, W = image.shape
    hilbert_indices = generate_hilbert_indices(order, dimensions=2)
    hilbert_image = image_to_hilbert(image, hilbert_indices)
    return hilbert_image, hilbert_indices

if __name__ == '__main__':

    # # 示例图像张量 (B, C, H, W)
    # B, C, H, W = 2, 3, 16, 16  # 例如一个 2x3x4x4 的图像张量
    # image = torch.rand(B, C, H, W)
    #
    # # 希尔伯特曲线的 order
    # order = int(np.log2(H * W) // 2)
    # # order = 1
    #
    # # 生成降维后的图像张量
    # hilbert_image, hilbert_indices = hilbert_reduce(image, order)
    # print(hilbert_image.shape)  # 输出形状应该是 (B, C, H*W)
    # print(hilbert_image)
    #
    # # 还原图像张量
    # restored_image = hilbert_to_image(hilbert_image, hilbert_indices, H, W)
    # print(restored_image.shape)  # 输出形状应该是 (B, C, H, W)
    # print(torch.allclose(image, restored_image))  # 检查还原的图像是否与原始图像相同

    a = torch.range(1,64).view(1,1,-1).resize(1,1,8,8)
    print(a)
    b = torch.range(1,16).view(1,1,-1).resize(1,1,4,4)
    oa = 3
    ob = 2
    ha,_ = hilbert_reduce(a,oa)
    _,lb = hilbert_reduce(b,ob)

    print(ha.shape)
    '''在维度扩增时，需要进行维度转换'''
    ha = ha.view(1,4, -1)
    print(ha.shape)
    ha = hilbert_to_image(ha,lb,4,4)


    print(ha)
    print(ha.shape)


