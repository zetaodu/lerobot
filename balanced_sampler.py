# balanced_sampler.py
import numpy as np
import torch
from torch.utils.data import Sampler
from pathlib import Path

class BalancedHumanRobotSampler(Sampler):
    """
    确保batch中human和robot数据各占50%的采样器
    
    Args:
        human_dataset: 人类数据集
        robot_dataset: 机器人数据集
        batch_size: 总batch大小（必须是偶数）
        shuffle: 是否打乱顺序
        drop_last: 是否丢弃最后不完整的batch
    """
    def __init__(
        self,
        human_dataset,
        robot_dataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 42
    ):
        if batch_size % 2 != 0:
            raise ValueError(f"batch_size必须是偶数，得到: {batch_size}")
        
        self.human_dataset = human_dataset
        self.robot_dataset = robot_dataset
        self.batch_size = batch_size
        self.half_batch = batch_size // 2
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        
        self.human_len = len(human_dataset)
        self.robot_len = len(robot_dataset)
        
        # 计算可以生成多少个完整的batch
        self.human_batches = self.human_len // self.half_batch
        self.robot_batches = self.robot_len // self.half_batch
        self.num_batches = min(self.human_batches, self.robot_batches)
        
        if self.num_batches == 0:
            raise ValueError(
                f"数据集太小，无法生成完整的batch。"
                f"human: {self.human_len}, robot: {self.robot_len}, half_batch: {self.half_batch}"
            )
        
        print(f"BalancedHumanRobotSampler初始化:")
        print(f"  Human数据: {self.human_len} 帧 -> {self.human_batches} 半批次")
        print(f"  Robot数据: {self.robot_len} 帧 -> {self.robot_batches} 半批次")
        print(f"  每个epoch的batch数: {self.num_batches}")
        print(f"  Batch大小: {self.batch_size} ({self.half_batch} human + {self.half_batch} robot)")
    
    # def __iter__(self):
    #     # 设置随机种子以保证可复现性
    #     rng = np.random.default_rng(self.seed)
        
    #     # 生成索引
    #     human_indices = np.arange(self.human_len)
    #     robot_indices = np.arange(self.robot_len)
        
    #     if self.shuffle:
    #         rng.shuffle(human_indices)
    #         rng.shuffle(robot_indices)
        
    #     # 生成balanced batches
    #     for i in range(self.num_batches):
    #         human_batch = human_indices[i * self.half_batch:(i + 1) * self.half_batch]
    #         robot_batch = robot_indices[i * self.half_batch:(i + 1) * self.half_batch]
            
    #         # 添加offset，因为robot数据在concatenated dataset中的位置
    #         robot_batch_with_offset = robot_batch + self.human_len
            
    #         # 合并并打乱（可选）
    #         combined_batch = np.concatenate([human_batch, robot_batch_with_offset])
    #         if self.shuffle:
    #             rng.shuffle(combined_batch)
            
    #         yield from combined_batch
        
    #     # 更新seed用于下一个epoch
    #     self.seed += 1
    def __iter__(self):
        # 设置随机种子以保证可复现性
        rng = np.random.default_rng(self.seed)
        
        # 生成索引
        human_indices = np.arange(self.human_len)
        robot_indices = np.arange(self.robot_len)
        
        if self.shuffle:
            rng.shuffle(human_indices)
            rng.shuffle(robot_indices)
        
        # 生成balanced batches
        for i in range(self.num_batches):
            human_batch = human_indices[i * self.half_batch:(i + 1) * self.half_batch]
            robot_batch = robot_indices[i * self.half_batch:(i + 1) * self.half_batch]
            
            # 添加offset，因为robot数据在concatenated dataset中的位置
            robot_batch_with_offset = robot_batch + self.human_len
            
            # 合并并打乱（可选）
            combined_batch = np.concatenate([human_batch, robot_batch_with_offset])
            if self.shuffle:
                rng.shuffle(combined_batch)
            
            yield combined_batch.tolist()  # 改这里：一次返回整个batch列表
        
        # 更新seed用于下一个epoch
        self.seed += 1

    def __len__(self):
        return self.num_batches * self.batch_size


class CombinedHumanRobotDataset(torch.utils.data.Dataset):
    """
    合并human和robot数据集
    """
    def __init__(self, human_dataset, robot_dataset):
        self.human_dataset = human_dataset
        self.robot_dataset = robot_dataset
        self.human_len = len(human_dataset)
        self.robot_len = len(robot_dataset)
        
        print(f"CombinedHumanRobotDataset:")
        print(f"  Human: {self.human_len} 帧")
        print(f"  Robot: {self.robot_len} 帧")
        print(f"  Total: {self.human_len + self.robot_len} 帧")
    
    def __len__(self):
        return self.human_len + self.robot_len
    
    def __getitem__(self, idx):
        if idx < self.human_len:
            sample = self.human_dataset[idx]
            # 添加标记表示这是human数据
            sample['data_source'] = 'human'
            return sample
        else:
            sample = self.robot_dataset[idx - self.human_len]
            sample['data_source'] = 'robot'
            return sample
    
    @property
    def meta(self):
        # 返回human数据集的meta（假设两者兼容）
        return self.human_dataset.meta
    
    @property
    def num_frames(self):
        return self.human_len + self.robot_len
    
    @property
    def num_episodes(self):
        return self.human_dataset.num_episodes + self.robot_dataset.num_episodes