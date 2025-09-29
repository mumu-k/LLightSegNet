import torch


def high_pass_filter(size, cutoff):
    """创建一个高通滤波器。

    Args:
        size: tuple, 张量的空间尺寸 (H, W)。
        cutoff: int, 高通滤波的截止频率。

    Returns:
        torch.Tensor, 高通滤波器。
    """
    H, W = size
    Y, X = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float())
    center = (H // 2, W // 2)
    distance = torch.sqrt((X - center[1]) ** 2 + (Y - center[0]) ** 2)
    filter = distance > cutoff
    return filter.float()


def apply_high_pass_filter(tensor, cutoff):
    """应用高通滤波器到输入张量。

    Args:
        tensor: torch.Tensor, 输入张量，形状为[B, 3, H, W]。
        cutoff: int, 高通滤波的截止频率。

    Returns:
        torch.Tensor, 经过高通滤波的张量。
    """
    B, C, H, W = tensor.shape
    # 进行傅里叶变换
    fft_tensor = torch.rfft(tensor, 2, normalized=True, onesided=False)

    # 创建高通滤波器
    filter = high_pass_filter((H, W), cutoff).to(tensor.device)
    filter = filter.unsqueeze(0).unsqueeze(0).unsqueeze(-1)  # 扩展维度以匹配张量形状
    filter = filter.expand(B, C, -1, -1, 2)  # 扩展到 [B, C, H, W, 2]

    # 应用高通滤波器
    filtered_fft_tensor = fft_tensor * filter

    # 进行逆傅里叶变换
    ifft_tensor = torch.irfft(filtered_fft_tensor, 2, normalized=True, onesided=False, signal_sizes=(H, W))

    return ifft_tensor


def Fourier_enhancement(tensor, cutoff):
    """主函数，处理输入张量并添加滤波后的张量。

    Args:
        tensor: torch.Tensor, 输入张量，形状为[B, 3, H, W]。
        cutoff: int, 高通滤波的截止频率。

    Returns:
        torch.Tensor, 处理后的张量，形状为[B, 3, H, W]。
    """
    _,_,h,w = tensor.shape
    cutoff = h*cutoff
    filtered_tensor = apply_high_pass_filter(tensor, cutoff)
    # result = tensor + filtered_tensor
    return filtered_tensor

if __name__ == '__main__':

    # 示例用法
    B, C, H, W = 4, 3, 256, 256  # 样本张量的形状
    tensor = torch.randn(B, C, H, W)  # 随机生成一个张量
    cutoff = 0.1  # 高通滤波的截止频率

    result_tensor = Fourier_enhancement(tensor, cutoff)
    print(result_tensor.shape)
