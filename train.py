import time
from pathlib import Path
import argparse
import random
import numpy as np
import matplotlib.cm as cm
import torch
import torch.nn as nn
from torch.autograd import Variable
from src.load_data import NewCustomDataset_all
import os
import torch.multiprocessing
from src.plot import plot_matching
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from src.network import Network

torch.set_grad_enabled(True)
torch.multiprocessing.set_sharing_strategy('file_system')

parser = argparse.ArgumentParser(
    description='Image pair matching and pose evaluation with SuperGlue',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)

parser.add_argument('--model', '-m', default='best_1_test_1_20_5s.pth',  # best_4_test_5_no_filter.pth
                    help='Give a model to test')
parser.add_argument('--model_save_name', '-m_in', default='',  # best_4_test_5_no_filter.pth
                    help='Give a model to train')
parser.add_argument(
    '--descriptor_dim', type=int, default=1,
    help='number of descriptor length'
    ' (Must be positive)')
parser.add_argument(
    '--batch_size', type=int, default=8,
    help='batch_size')
parser.add_argument(
    '--train_path', type=str, default='/mnt/241666038D63BDFD/met/PycharmProjects/data_prepare_G/Output/train_data_5_points5/',#/home/lsp/matchpoint/data_prepare_G/new_train_data_5s_no_filter/
    help='Path to the directory of training imgs.')
parser.add_argument(
    '--learning_rate', type=int, default=0.0001,
    help='Learning rate')
parser.add_argument(
    '--viz', action='store_true',
    help='Visualize the matches and dump the plots')
parser.add_argument(
    '--eval', action='store_true',
    help='Perform the evaluation'
            ' (requires ground truth pose and intrinsics)')
parser.add_argument(
    '--max_keypoints', type=int, default=1024,
    help='Maximum number of keypoints detected by Superpoint'
            ' (\'-1\' keeps all keypoints)')
parser.add_argument(
    '--keypoint_threshold', type=float, default=0.005,
    help='SuperPoint keypoint detector confidence threshold')
parser.add_argument(
    '--nms_radius', type=int, default=4,
    help='SuperPoint Non Maximum Suppression (NMS) radius'
    ' (Must be positive)')
parser.add_argument(
    '--sinkhorn_iterations', type=int, default=20,
    help='Number of Sinkhorn iterations performed by SuperGlue')
parser.add_argument(
    '--match_threshold', type=float, default=0.2,
    help='SuperGlue match threshold')
parser.add_argument(
    '--resize_float', action='store_true',
    help='Resize the image after casting uint8 to float')

parser.add_argument(
    '--cache', action='store_true',
    help='Skip the pair if output .npz files are already found')
parser.add_argument(
    '--show_keypoints', action='store_true',
    help='Plot the keypoints in addition to the matches')
parser.add_argument(
    '--fast_viz', action='store_true',
    help='Use faster image visualization based on OpenCV instead of Matplotlib')
parser.add_argument(
    '--viz_extension', type=str, default='png', choices=['png', 'pdf'],
    help='Visualization file extension. Use pdf for highest-quality.')

parser.add_argument(
    '--opencv_display', action='store_true',
    help='Visualize via OpenCV before saving output images')
parser.add_argument(
    '--shuffle', action='store_true',
    help='Shuffle ordering of pairs before processing')
parser.add_argument(
    '--max_length', type=int, default=-1,
    help='Maximum number of pairs to evaluate')

parser.add_argument(
    '--epoch', type=int, default=4000,
    help='Number of epoches')
parser.add_argument(
    '--num_samples', type=int, default=-1,
    help='Number of samples to randomly select for training. -1 means all.')
parser.add_argument(
    '--patience', type=int, default=5,
    help='Number of epochs to wait for improvement before stopping.')
random.seed(2)




def test(model1, testloader1):
    model1.eval()
    total_tp, total_fp, total_fn = 0, 0, 0
    total_time = 0.0
    n_yes = 0
    n_sum = 0
    n_no = 0

    # 收集绘图数据
    plot_dir = Path(opt.eval_output_dir) / 'match_plot5s'
    plot_dir.mkdir(exist_ok=True, parents=True)


    samples_to_plot = []
    num_plots = 10
    rng = random.Random(42)  # 固定随机种子

    with torch.no_grad():
        for i, pred in enumerate(testloader1):
            # 数据迁移到GPU
            for k in pred:
                if k not in ['file_name', 'image0', 'image1']:
                    if isinstance(pred[k], torch.Tensor):
                        pred[k] = pred[k].cuda()
                    else:
                        pred[k] = torch.stack(pred[k]).cuda()

            start_time = time.time()
            data = network(pred)
            total_time += time.time() - start_time

            # 原有指标计算
            n_yes += data['num_yes'].item()
            n_no += data['num_no'].item()
            n_sum += data['num_none'].item()

            tp = data['TP']
            fp = data['FP']
            fn = data['FN']
            total_tp += tp
            total_fp += fp
            total_fn += fn

            # 收集绘图数据
            batch_size = pred['keypoints0'].size(0)
            for b in range(batch_size):
                if len(samples_to_plot) >= num_plots:
                    break
                    # 收集数据，包括标签
                trj0 = pred['trj0'][b].cpu().numpy()
                trj1 = pred['trj1'][b].cpu().numpy()
                all_matches = pred['all_matches'][b].cpu().numpy()
                indices0 = data['indices0'][b].cpu().numpy()
                labels = pred['labels'][b].cpu().numpy()
                # 检查是否存在错误匹配
                # 检查是否存在错误匹配
                has_error = any((indices0[i] != -1) and (all_matches[i, indices0[i]] == 0)
                                for i in range(len(indices0)))

                # 优先保存错误样本，或随机补充
                if has_error or (len(samples_to_plot) < num_plots and rng.random() < 0.5):
                    samples_to_plot.append({
                        'trj0': trj0,
                        'trj1': trj1,
                        'all_matches': all_matches,
                        'indices0': indices0,
                        'labels': labels
                    })
                # 如果已收集足够样本，提前退出循环
            if len(samples_to_plot) >= num_plots:
                break

                # 保存图像
    save_dir = "matching_plots"
    os.makedirs(save_dir, exist_ok=True)
    for i in range(len(samples_to_plot)):
        filename = os.path.join(save_dir, f"match_{i}.png")
        try:
            plot_matching(sample=samples_to_plot[i], filename=filename)
        except Exception as e:
            print(f"Error plotting sample {i}: {str(e)}")


    # 计算指标
    ac = n_yes / (n_yes + n_no) if (n_yes + n_no) > 0 else 0
    aac = n_yes / n_sum if n_sum > 0 else 0
    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
    avg_time = total_time / len(testloader1.dataset)

    return precision, recall, f1_score, avg_time


def plot_matching(sample, filename):
    trj0 = sample['trj0']  # [13,20,2]
    trj1 = sample['trj1']
    all_matches = sample['all_matches']  # [13,13]
    indices0 = sample['indices0']  # [13]
    labels = sample['labels']  # [13,2]

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    # 提取所有真实ID并分配颜色
    uav1_ids = labels[:, 0]
    uav2_ids = labels[:, 1]
    all_ids = np.concatenate([uav1_ids, uav2_ids])
    unique_ids = np.unique(all_ids)
    id_to_color = {id: idx % 20 for idx, id in enumerate(unique_ids)}
    color_map = plt.cm.tab20

    # 绘制无人机1的轨迹
    for t in range(trj0.shape[0]):
        target_id = labels[t][0]
        color = color_map(id_to_color[target_id])
        x = trj0[t, :, 0]
        y = trj0[t, :, 1]
        ax1.plot(x, y, color=color, linewidth=1)
        ax1.scatter(x[0], y[0], color=color, s=10)

    # 绘制无人机2的轨迹
    for t in range(trj1.shape[0]):
        target_id = labels[t][1]
        color = color_map(id_to_color[target_id])
        x = trj1[t, :, 0]
        y = trj1[t, :, 1]
        ax2.plot(x, y, color=color, linewidth=1)
        ax2.scatter(x[0], y[0], color=color, s=10)

    # 绘制连接线
    points0 = trj0[:, 0, :]
    points1 = trj1[:, 0, :]

    for i, j in enumerate(indices0):
        if j == -1:
            continue
        x1, y1 = points0[i]
        x2, y2 = points1[j]
        is_correct = all_matches[i, j] == 1
        color = 'green' if is_correct else 'red'
        con = ConnectionPatch(
            xyA=(x1, y1), xyB=(x2, y2),
            coordsA=ax1.transData, coordsB=ax2.transData,
            axesA=ax1, axesB=ax2, color=color, linewidth=1, linestyle='--', alpha=0.7
        )
        fig.add_artist(con)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()



# def plot_matching(sample, filename):
#     trj0 = sample['trj0']  # [13,20,2]
#     trj1 = sample['trj1']
#     all_matches = sample['all_matches']  # [13,13]
#     indices0 = sample['indices0']  # [13]
#
#     fig = plt.figure(figsize=(12, 6))
#     ax1 = fig.add_subplot(121)
#     ax2 = fig.add_subplot(122)
#
#     # 绘制无人机1的轨迹
#     for t in range(trj0.shape[0]):
#         x = trj0[t, :, 0]
#         y = trj0[t, :, 1]
#         ax1.plot(x, y, color=plt.cm.tab20(t), linewidth=1)
#         ax1.scatter(x[0], y[0], color=plt.cm.tab20(t), s=10)
#     ax1.set_title('UAV1 Trajectories')
#     ax1.set_xlabel('X')
#     ax1.set_ylabel('Y')
#
#     # 绘制无人机2的轨迹
#     for t in range(trj1.shape[0]):
#         x = trj1[t, :, 0]
#         y = trj1[t, :, 1]
#         ax2.plot(x, y, color=plt.cm.tab20(t), linewidth=1)
#         ax2.scatter(x[0], y[0], color=plt.cm.tab20(t), s=10)
#     ax2.set_title('UAV2 Trajectories')
#     ax2.set_xlabel('X')
#     ax2.set_ylabel('Y')
#
#     # 绘制连接线（使用第一个点作为锚点）
#     points0 = trj0[:, 0, :]  # 无人机1的轨迹起点
#     points1 = trj1[:, 0, :]  # 无人机2的轨迹起点
#
#     for i, j in enumerate(indices0):
#         if j == -1:
#             continue
#         x1, y1 = points0[i]
#         x2, y2 = points1[j]
#         # 确定是否匹配正确
#         is_correct = all_matches[i, j] == 1
#         color = 'green' if is_correct else 'red'
#         # 添加连接线
#         con = ConnectionPatch(
#             xyA=(x1, y1), xyB=(x2, y2),
#             coordsA=ax1.transData, coordsB=ax2.transData,
#             axesA=ax1, axesB=ax2, color=color, linewidth=1, linestyle='--', alpha=0.7
#         )
#         fig.add_artist(con)
#
#     plt.tight_layout()
#     plt.savefig(filename, dpi=300, bbox_inches='tight')
#     plt.close()
# def test(model1, testloader1):
#     model1.eval()
#     total_tp, total_fp, total_fn = 0, 0, 0
#     total_time = 0.0
#     n_yes = 0
#     n_sum = 0
#     n_no = 0
#
#     with torch.no_grad():
#         for i, pred in enumerate(testloader1):
#             # 数据迁移到GPU
#             for k in pred:
#                 if k not in ['file_name', 'image0', 'image1']:
#                     if isinstance(pred[k], torch.Tensor):
#                         pred[k] = pred[k].cuda()
#                     else:
#                         pred[k] = torch.stack(pred[k]).cuda()
#
#             start_time = time.time()
#             data = superglue(pred)
#             total_time += time.time() - start_time
#
#             # 原有指标计算
#             n_yes += data['num_yes'].item()
#             n_no += data['num_no'].item()
#             n_sum += data['num_none'].item()
#
#             # # 生成预测匹配矩阵
#             # indices0 = data['indices0'].cpu().numpy()  # [B, N]
#             # labels = pred['all_matches'].cpu().numpy()  # [B, N+1, M+1]
#             #
#             # batch_size = indices0.shape[0]
#             # matches_pred = np.zeros_like(labels)
#             #
#             # for b in range(batch_size):
#             #     valid = indices0[b] != -1
#             #     cols = indices0[b][valid]
#             #     rows = np.where(valid)[0]
#             #     matches_pred[b, rows, cols] = 1
#
#             # # 计算指标
#             # tp = np.sum((matches_pred == 1) & (labels == 1))
#             # fp = np.sum((matches_pred == 1) & (labels == 0))
#             # fn = np.sum((matches_pred == 0) & (labels == 1))
#             tp = data['TP']
#             fp = data['FP']
#             fn = data['FN']
#             total_tp += tp
#             total_fp += fp
#             total_fn += fn
#
#     # 计算最终指标
#     ac = n_yes / (n_yes + n_no) if (n_yes + n_no) > 0 else 0
#     aac = n_yes / n_sum if n_sum > 0 else 0
#     precision = total_tp / (total_tp + total_fp + 1e-8)
#     recall = total_tp / (total_tp + total_fn + 1e-8)
#     f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
#     avg_time = total_time / len(testloader1.dataset)
#
#     return precision, recall,f1_score, avg_time


if __name__ == '__main__':
    opt = parser.parse_args()
    # print(opt)#Notesp  print

    # make sure the flags are properly used
    assert not (opt.opencv_display and not opt.viz), 'Must use --viz with --opencv_display'
    assert not (opt.opencv_display and not opt.fast_viz), 'Cannot use --opencv_display without --fast_viz'
    assert not (opt.fast_viz and not opt.viz), 'Must use --viz with --fast_viz'
    assert not (opt.fast_viz and opt.viz_extension == 'pdf'), 'Cannot use pdf extension with --fast_viz'

    # store viz results
    eval_output_dir = Path(opt.eval_output_dir)
    eval_output_dir.mkdir(exist_ok=True, parents=True)
    # print('Will write visualization images to',
    #     'directory \"{}\"'.format(eval_output_dir)) #Notesp  print
    descriptor_dim = opt.descriptor_dim
    if opt.descriptor_dim < 1.5: #NOTEsp 点数为1的话 就用4维的向量
        descriptor_dim = 4
    config = {

        'network': {
            'weights': opt.superglue,
            'sinkhorn_iterations': opt.sinkhorn_iterations,
            'match_threshold': opt.match_threshold,
            'descriptor_dim': descriptor_dim
        }
    }

    # load training data

    train_set = NewCustomDataset_all(opt.train_path+"train", 'train', opt.descriptor_dim)
    test_set = NewCustomDataset_all(opt.train_path+"test", 'test', opt.descriptor_dim)
    train_loader = torch.utils.data.DataLoader(dataset=train_set, shuffle=False, batch_size=opt.batch_size, drop_last=False)
    test_loader = torch.utils.data.DataLoader(dataset=test_set, shuffle=False, batch_size=opt.batch_size)

    # dl = DataLoader(my_ds, batch_size=64, shuffle=True, num_workers=1)

    network = Network(config.get('superglue', {}))

    if torch.cuda.is_available():
        network.cuda() # make sure it trains on GPU
    else:
        print("### CUDA not available ###")
    ac_best = 0
    if len(opt.model) == 0: # 决定测试还是训练
        optimizer = torch.optim.Adam(network.parameters(), lr=opt.learning_rate)
        mean_loss = []
        best_aac = 0.0
        no_improve = 0
        # start training
        for epoch in range(1, opt.epoch+1):
            epoch_loss = 0
            network.train()
            for i, pred in enumerate(train_loader):
                for k in pred:
                    if k != 'file_name' and k!='image0' and k!='image1':
                        if type(pred[k]) == torch.Tensor:
                            pred[k] = Variable(pred[k].cuda())
                        else:
                            pred[k] = Variable(torch.stack(pred[k]).cuda())

                data = network(pred)
                for k, v in pred.items():
                    pred[k] = v[0]
                pred = {**pred, **data}

                if pred['skip_train'] == True: # image has no keypoint
                    continue

                # process loss
                Loss = pred['loss']
                epoch_loss += Loss.item()
                mean_loss.append(Loss)

                network.zero_grad()
                Loss.backward()
                optimizer.step()

                # for every 50 images, print progress and visualize the matches
                if (i+1) % 1 == 0:
                    # print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                    #     .format(epoch, opt.epoch, i+1, len(train_loader), torch.mean(torch.stack(mean_loss)).item()))
                    mean_loss = []




            # save checkpoint when an epoch finishes
            epoch_loss /= len(train_loader)
            # model_out_path = "model_epoch_{}.pth".format(epoch)
            model_out_path = opt.model_save_name
            precision, recall, f1, avg_time = test(network, test_loader)

            if precision+recall>ac_best:
                ac_best = precision+recall
                torch.save(network.state_dict(), model_out_path)
                print ('Epoch [{}/{}], Checkpoint saved to {} precision:{} recall:{}'
                    .format(epoch, opt.epoch,  model_out_path, precision,recall))
            if  precision > best_aac:
                best_aac = precision
                no_improve = 0
                torch.save(network.state_dict(), 'best_model.pth')
            else:
                no_improve += 1
                if no_improve >= opt.patience:
                    print("Early stopping triggered.")
                    break

    else:
        # saved_model = torch.load(args.model)
        network.load_state_dict(torch.load(opt.model))
        # model = torch.load(opt.model)
        test_precision, test_recall, test_f1, test_time = test(network, test_loader)
        print(f"""
        Evaluation Results:
        - Precision (精确率): {test_precision:.4f}
        - Recall   (召回率): {test_recall:.4f}
        - F1-score (调和平均): {test_f1:.4f}
        - Avg Time: {test_time:.4f}s/sample
        """)



