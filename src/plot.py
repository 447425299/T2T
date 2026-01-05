import  os
import numpy as np


import matplotlib.pyplot as plt

from matplotlib import transforms


def plot_matching(sample, sample_idx, output_dir='plots'):
    os.makedirs(output_dir, exist_ok=True)
    trj0 = sample['trj0']
    trj1 = sample['trj1']
    all_matches = sample['all_matches']
    indices0 = sample['indices0']

    # 提取真实匹配对和预测匹配对
    true_pairs = np.argwhere(all_matches[:-1, :-1] == 1)
    pred_pairs = [(i, j) for i, j in enumerate(indices0) if j != -1 and j < all_matches.shape[1] - 1]

    # 创建单一画布
    plt.figure(figsize=(10, 6))  # 显式控制画布大小
    ax = plt.gca()

    # 生成颜色映射
    colors = plt.cm.tab20(np.linspace(0, 1, len(trj0)))

    # 绘制轨迹0（左侧偏移）
    offset = 0.2  # 左右轨迹的水平偏移量
    for i in range(len(trj0)):
        points = trj0[i] - [offset, 0]  # 向左偏移
        ax.plot(points[:, 0], points[:, 1],
                color=colors[i], linewidth=1,
                marker='o', markersize=3, alpha=0.7)

    # 绘制轨迹1（右侧偏移）
    for j in range(len(trj1)):
        points = trj1[j] + [offset, 0]  # 向右偏移
        ax.plot(points[:, 0], points[:, 1],
                color=colors[j], linewidth=1,
                marker='o', markersize=3, alpha=0.7)

    # 设置统一坐标范围
    all_points = np.concatenate([trj0.reshape(-1, 2), trj1.reshape(-1, 2)])
    x_min, y_min = all_points.min(axis=0)
    x_max, y_max = all_points.max(axis=0)
    margin = 0.2  # 固定边距比例
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)

    # 绘制连接线
    for (i, j) in pred_pairs:
        # 获取轨迹末端点
        x0, y0 = trj0[i][-1, :] - [offset, 0]
        x1, y1 = trj1[j][-1, :] + [offset, 0]

        # 判断匹配是否正确
        is_correct = all_matches[i, j] == 1
        color = 'green' if is_correct else 'red'

        # 直接绘制连线
        ax.plot([x0, x1], [y0, y1],
                color=color, linewidth=1,
                alpha=0.5, linestyle='--')

    plt.title(f'Matching Results (Sample {sample_idx})')
    plt.savefig(os.path.join(output_dir, f'match_plot_{sample_idx}.png'),
                bbox_inches='tight', dpi=150)  # 降低dpi
    plt.close()

# def plot_matching(sample, sample_idx, output_dir='plots'):
#     os.makedirs(output_dir, exist_ok=True)
#     trj0 = sample['trj0']
#     trj1 = sample['trj1']
#     all_matches = sample['all_matches']
#     indices0 = sample['indices0']
#
#     # 提取真实匹配对（排除虚拟节点）
#     true_pairs = np.argwhere(all_matches[:-1, :-1] == 1)
#     # 提取预测匹配对
#     pred_pairs = []
#     for i in range(len(indices0)):
#         j = indices0[i]
#         if j != -1 and j < all_matches.shape[1] - 1:  # 排除虚拟节点
#             pred_pairs.append((i, j))
#
#     # 确定预测对是否正确
#     correct = []
#     for i, j in pred_pairs:
#         if all_matches[i, j] == 1:
#             correct.append(True)
#         else:
#             correct.append(False)
#
#     # 创建左右子图
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
#
#     # 生成颜色映射
#     colors = plt.cm.tab20(np.linspace(0, 1, len(trj0)))
#
#     # 绘制左图（无人机0的轨迹）
#     for i in range(len(trj0)):
#         points = trj0[i]  # (20, 2)
#         ax1.plot(points[:, 0], points[:, 1], color=colors[i], linewidth=1, marker='o', markersize=3, alpha=0.7)
#
#     # 绘制右图（无人机1的轨迹）
#     for j in range(len(trj1)):
#         points = trj1[j]
#         ax2.plot(points[:, 0], points[:, 1], color=colors[j], linewidth=1, marker='o', markersize=3, alpha=0.7)
#
#     # 设置坐标范围
#     all_points = np.concatenate([trj0.reshape(-1, 2), trj1.reshape(-1, 2)], axis=0)
#     x_min, y_min = all_points.min(axis=0)
#     x_max, y_max = all_points.max(axis=0)
#     margin_x = (x_max - x_min) * 0.1
#     margin_y = (y_max - y_min) * 0.1
#     ax1.set_xlim(x_min - margin_x, x_max + margin_x)
#     ax1.set_ylim(y_min - margin_y, y_max + margin_y)
#     ax2.set_xlim(x_min - margin_x, x_max + margin_x)
#     ax2.set_ylim(y_min - margin_y, y_max + margin_y)
#
#     # 绘制连接线（跨子图）
#     for (i, j), is_correct in zip(pred_pairs, correct):
#         # 获取轨迹的最后一个点作为连接点
#         x0, y0 = trj0[i][-1, 0], trj0[i][-1, 1]
#         x1, y1 = trj1[j][-1, 0], trj1[j][-1, 1]
#         color = 'green' if is_correct else 'red'
#
#         # 转换坐标到figure坐标系
#         xy1 = ax1.transData.transform((x0, y0))
#         xy2 = ax2.transData.transform((x1, y1))
#
#         # 在figure上添加线
#         line = plt.Line2D((xy1[0], xy2[0]), (xy1[1], xy2[1]),
#                           transform=fig.transFigure, color=color,
#                           linewidth=1, alpha=0.5)
#         fig.add_artist(line)
#
#     ax1.set_title('Drone 1')
#     ax2.set_title('Drone 2')
#     plt.suptitle(f'Matching Results (Sample {sample_idx})')
#
#     # 保存图像
#     plt.savefig(os.path.join(output_dir, f'match_plot_{sample_idx}.png'),
#                 bbox_inches='tight', dpi=300)
#     plt.close()
