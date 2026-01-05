import numpy as np
import torch
import os
import cv2
import pickle
import random
import datetime

from scipy.spatial.distance import cdist
from torch.utils.data import Dataset

class NewCustomDataset(Dataset):
    def __init__(self, data_path: str, target_nums: int = 13):
        """

        :param data_path: 数据存放路径
        :param seq_length: 序列长度
        """
        self.data_path = data_path
        self.target_nums = target_nums

        self.label_suffix = "_label"

        all_data_files = os.listdir(data_path)
        self.x_data_files = []
        self.label_files = []
        for file in all_data_files:
            if file.count(self.label_suffix):
                x_data_file = file.replace(self.label_suffix, "")
                if x_data_file in all_data_files:
                    self.x_data_files.append(x_data_file)
                    self.label_files.append(file)
                else:
                    continue

    def __len__(self):
        return len(self.x_data_files)

    def __getitem__(self, index):
        x_data = torch.tensor(
            np.load(os.path.join(self.data_path, self.x_data_files[index])),
            dtype=torch.float32,
        )
        label_id = torch.tensor(
            np.load(os.path.join(self.data_path, self.label_files[index])),
            dtype=torch.int16,
        )

        if torch.isnan(x_data).any() or torch.isnan(label_id).any():
            raise ValueError

        rdm0 = [random.randint(0, self.target_nums-1) for _ in range(self.target_nums)]
        rdm1 = [random.randint(0, self.target_nums-1) for _ in range(self.target_nums)]
        #
        # rdm0 = random.randint(8, x_data.size(1)-1)
        # rdm1 = random.randint(8, x_data.size(1)-1)

        x_data0, x_data1 = x_data[0, :, :], x_data[1, :, :]

        # x_data0[rdm0], x_data1[rdm1] = 1, 1

        label_data = torch.zeros((self.target_nums, self.target_nums), dtype=torch.float32)
        for i in range(self.target_nums):
            uav1_target_id = label_id[i][0]-1
            uav2_target_id = label_id[i][1]-1
            label_data[uav1_target_id][uav2_target_id] = 1
            # if uav1_target_id in rdm0:
            #     label_data[uav1_target_id][uav2_target_id] = 0
            #     label_data[uav1_target_id][13] = 1
            # if uav2_target_id in rdm1:
            #     label_data[uav1_target_id ][uav2_target_id] = 0
            #     label_data[13][uav2_target_id] = 1


        # for row in rdm0[::-1]:  # 逆序遍历是为了避免索引问题
        #     x_data0 = torch.cat((x_data0[:row], x_data0[row + 1:]), dim=0)
        #
        # for row in rdm1[::-1]:  # 逆序遍历是为了避免索引问题
        #     x_data1 = torch.cat((x_data1[:row], x_data1[row + 1:]), dim=0)

        a = 4

        return{
            'keypoints0': x_data0[:, 0],
            'keypoints1': x_data1[:, 0],
            'descriptors0': x_data0[:, :a,0]/x_data0[:, :a, 1], # NOTEsp 用的除法
            'descriptors1': x_data1[:, :a,0]/x_data1[:, :a, 1],
            'rdm0': rdm0,
            'rdm1': rdm1,
            'trj0': x_data0[:, :a],#NOTEsp 用于画图
            'trj1': x_data1[:, :a],
            # 'image1': warped,
            'all_matches': label_data.transpose(0, 1),
            # 'file_name': file_name
        }

        # return x_data[0], x_data[1], label_data

# NOTEsp 加入了其他属性信息 大小等
class NewCustomDataset_all(Dataset):
    def __init__(self, data_path: str, model: str='test', target_length: int = 8, target_nums: int = 13,num_samples: int = -1):
        """

        :param data_path: 数据存放路径
        :param seq_length: 序列长度
        """
        self.data_path = data_path
        self.target_nums = target_nums
        self.model = model
        self.target_length = target_length

        # if model == 'test':
        #     random.seed(1)

        all_data_files = os.listdir(data_path)
        self.all_data = []
        for file in all_data_files:
            with open(os.path.join(data_path, file), 'rb') as f:
                data = pickle.load(f)
                # if model == 'test':
                #     rdm0 = [random.randint(0, target_nums - 1) for _ in range(target_nums)]
                #     rdm1 = [random.randint(0, target_nums - 1) for _ in range(target_nums)]
                #     unique_vec0 = sorted(list(set(rdm0)))
                #     unique_vec1 = sorted(list(set(rdm1)))
                #     data['position'] = data['position'][:, unique_vec0, :, :]
                #     data['relative_velocity'] = data['relative_velocity'][:, unique_vec0, :, :]
                #     data['size_seq'] = data['position'][:, unique_vec0, :, :]
                    # desc0, kpts0, desc1, kpts1 = desc01[:, unique_vec0], kpts01[:, unique_vec0], desc11[:,
                    # a = 1
                self.all_data.append(data)

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, index):
        cur_data = self.all_data[index]

        x_data_0 = dict(
            pos_seq=torch.tensor(cur_data['position'][0], dtype=torch.float32),
            vr_seq=torch.tensor(cur_data['relative_velocity'][0], dtype=torch.float32),
            size_seq=torch.tensor(cur_data['size_seq'][0], dtype=torch.float32),
        )
        x_data_1 = dict(
            pos_seq=torch.tensor(cur_data['position'][1], dtype=torch.float32),
            vr_seq=torch.tensor(cur_data['relative_velocity'][1], dtype=torch.float32),
            size_seq=torch.tensor(cur_data['size_seq'][1], dtype=torch.float32),
        )

        label_id = torch.tensor(cur_data['label'], dtype=torch.int16)

        # for debugging
        for val1, val2 in zip(x_data_0.values(), x_data_1.values()):
            if torch.isnan(val1).any() or torch.isnan(val2).any():
                raise ValueError
        if torch.isnan(label_id).any():
            raise ValueError

        # if torch.isnan(list(x_data_0.values())).any() or torch.isnan(list(x_data_1.values())).any() or torch.isnan(
        #         label_id).any():
        #     raise ValueError

        label_data = torch.zeros((self.target_nums, self.target_nums), dtype=torch.float32)
        for i in range(self.target_nums):
            uav1_target_id = label_id[i][0]
            uav2_target_id = label_id[i][1]    # bug fixed, liu zhenyu
            label_data[uav1_target_id - 1][uav2_target_id - 1] = 1

        rdm0 = [random.randint(0, self.target_nums-1) for _ in range(self.target_nums)]
        rdm1 = [random.randint(0, self.target_nums-1) for _ in range(self.target_nums)]

        # if self.model == 'test':
        a = self.target_length #NOTEsp 轨迹的长度,为1则用其他信息
        kpt0 = x_data_0['pos_seq'][:, 0, :]
        kpt1 = x_data_1['pos_seq'][:, 0, :]

        if a > 1.5:
            desc0 = x_data_0['pos_seq'][:, :a, 0]/x_data_0['pos_seq'][:, :a, 1]  # NOTEsp 用的除法
            desc1 = x_data_1['pos_seq'][:, :a, 0]/x_data_1['pos_seq'][:, :a, 1]
        else:
            kpt0min = kpt0.min(0)[0]
            kpt0max = kpt0.max(0)[0]
            kpt1min = kpt1.min(0)[0]
            kpt1max = kpt1.max(0)[0]

            x0 = (kpt0 - kpt0min) / (kpt0max - kpt0min)
            x1 = (kpt1 - kpt1min) / (kpt1max - kpt1min)
            desc0 = torch.cat([x_data_0['pos_seq'][:, :a, 0] / x_data_0['pos_seq'][:, :a, 1], x_data_0['vr_seq'][:, :a, 0], x_data_0['size_seq'][:, :a, 0], x_data_0['size_seq'][:, :a, 1]],1)
            desc1 = torch.cat([x_data_1['pos_seq'][:, :a, 0] / x_data_1['pos_seq'][:, :a, 1], x_data_1['vr_seq'][:, :a, 0], x_data_1['size_seq'][:, :a, 0], x_data_1['size_seq'][:, :a, 1]],1)


        return{
            'keypoints0': kpt0,
            'keypoints1': kpt1,
            # 'descriptors0': x_data_0['pos_seq'][:, :a, 0]/x_data_0['pos_seq'][:, :a, 1], # NOTEsp 用的除法
            # 'descriptors1': x_data_1['pos_seq'][:, :a, 0]/x_data_1['pos_seq'][:, :a, 1],
            'descriptors0': desc0,  # NOTEsp 用的除法
            'descriptors1': desc1,
            'rdm0': rdm0,
            'rdm1': rdm1,
            'trj0': x_data_0['pos_seq'][:, :5],#NOTEsp 用于画图
            'trj1': x_data_1['pos_seq'][:, :5],
            'all_matches': label_data.transpose(0, 1),
            'labels':label_id
        }


class NewCustomDataset_test(Dataset): #NOTEsp 读整个场景数据
    def __init__(self, data_path: str, model: str='test', target_length: int = 8, target_nums: int = 13, i_interval = 1):
        """

        :param data_path: 数据存放路径
        :param seq_length: 序列长度
        """
        # assert "whole" in data_path, "the whole data path may not correct."
        self.data_path = data_path
        self.target_nums = target_nums
        self.model = model
        self.target_length = target_length
        self.uavname = ['uav1', 'uav2', 'uav3', 'uav4', 'uav5', 'uav6', 'uav7', 'uav8', 'uav9']
        self.i_interval = i_interval

        # if model == 'test':
        #     random.seed(1)

        all_data_files = os.listdir(data_path)
        self.all_data = []
        for file in all_data_files:
            with open(os.path.join(data_path, file), 'rb') as f:
                data = pickle.load(f)
                # if model == 'test':
                #     rdm0 = [random.randint(0, target_nums - 1) for _ in range(target_nums)]
                #     rdm1 = [random.randint(0, target_nums - 1) for _ in range(target_nums)]
                #     unique_vec0 = sorted(list(set(rdm0)))
                #     unique_vec1 = sorted(list(set(rdm1)))
                #     data['position'] = data['position'][:, unique_vec0, :, :]
                #     data['relative_velocity'] = data['relative_velocity'][:, unique_vec0, :, :]
                #     data['size_seq'] = data['position'][:, unique_vec0, :, :]
                    # desc0, kpts0, desc1, kpts1 = desc01[:, unique_vec0], kpts01[:, unique_vec0], desc11[:,
                    # a = 1
                self.all_data.append(data)

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, index):
        cur_data = self.all_data[index]
        dataout = []

        for ii in range(9 - self.i_interval):
            cur_data_0 = cur_data[self.uavname[ii]]
            cur_data_1 = cur_data[self.uavname[ii+self.i_interval]]

            x_data_0 = dict(
                pos_seq=torch.tensor(cur_data_0['position'], dtype=torch.float32),
                vr_seq=torch.tensor(cur_data_0['relative_velocity'], dtype=torch.float32),
                size_seq=torch.tensor(cur_data_0['size_seq'], dtype=torch.float32),
            )
            x_data_1 = dict(
                pos_seq=torch.tensor(cur_data_1['position'], dtype=torch.float32),
                vr_seq=torch.tensor(cur_data_1['relative_velocity'], dtype=torch.float32),
                size_seq=torch.tensor(cur_data_1['size_seq'], dtype=torch.float32),
            )

            # label_id = torch.tensor(cur_data['label'], dtype=torch.int16)

            # for debugging
            for val1, val2 in zip(x_data_0.values(), x_data_1.values()):
                if torch.isnan(val1).any() or torch.isnan(val2).any():
                    raise ValueError
            # if torch.isnan(label_id).any():
            #     raise ValueError

            # if torch.isnan(list(x_data_0.values())).any() or torch.isnan(list(x_data_1.values())).any() or torch.isnan(
            #         label_id).any():
            #     raise ValueError

            label_data = torch.eye(self.target_nums, dtype=torch.float32)
            # for i in range(self.target_nums):
            #     uav1_target_id = label_id[i][0]
            #     uav2_target_id = label_id[i][1]    # bug fixed, liu zhenyu
            #     label_data[uav1_target_id - 1][uav2_target_id - 1] = 1

            rdm0 = [random.randint(0, self.target_nums-1) for _ in range(self.target_nums)]
            rdm1 = [random.randint(0, self.target_nums-1) for _ in range(self.target_nums)]

            # if self.model == 'test':
            a = self.target_length #NOTEsp 轨迹的长度,为1则用其他信息
            kpt0 = x_data_0['pos_seq'][:, 0, :]
            kpt1 = x_data_1['pos_seq'][:, 0, :]

            if a > 1.5:
                desc0 = x_data_0['pos_seq'][:, :a, 0]/x_data_0['pos_seq'][:, :a, 1]  # NOTEsp 用的除法
                desc1 = x_data_1['pos_seq'][:, :a, 0]/x_data_1['pos_seq'][:, :a, 1]
            else:
                kpt0min = kpt0.min(0)[0]
                kpt0max = kpt0.max(0)[0]
                kpt1min = kpt1.min(0)[0]
                kpt1max = kpt1.max(0)[0]

                x0 = (kpt0 - kpt0min) / (kpt0max - kpt0min)
                x1 = (kpt1 - kpt1min) / (kpt1max - kpt1min)
                desc0 = torch.cat([x_data_0['pos_seq'][:, :a, 0] / x_data_0['pos_seq'][:, :a, 1], x_data_0['vr_seq'][:, :a, 0], x_data_0['size_seq'][:, :a, 0], x_data_0['size_seq'][:, :a, 1]],1)
                desc1 = torch.cat([x_data_1['pos_seq'][:, :a, 0] / x_data_1['pos_seq'][:, :a, 1], x_data_1['vr_seq'][:, :a, 0], x_data_1['size_seq'][:, :a, 0], x_data_1['size_seq'][:, :a, 1]],1)

            dataout.append({'keypoints0': kpt0,
            'keypoints1': kpt1,
            # 'descriptors0': x_data_0['pos_seq'][:, :a, 0]/x_data_0['pos_seq'][:, :a, 1], # NOTEsp 用的除法
            # 'descriptors1': x_data_1['pos_seq'][:, :a, 0]/x_data_1['pos_seq'][:, :a, 1],
            'descriptors0': desc0,  # NOTEsp 用的除法
            'descriptors1': desc1,
            'rdm0': rdm0,
            'rdm1': rdm1,
            'trj0': x_data_0['pos_seq'][:, :a],#NOTEsp 用于画图
            'trj1': x_data_1['pos_seq'][:, :a],
            'all_matches': label_data,
             })


        return dataout

