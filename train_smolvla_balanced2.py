# train_smolvla_balanced.py
from numpy.ma import masked_values
import torch
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.optim.factory import make_optimizer_and_scheduler
from balanced_sampler import BalancedHumanRobotSampler, CombinedHumanRobotDataset
import logging
from tqdm import tqdm
from lerobot.configs.types import FeatureType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
from torch.utils.data import ConcatDataset

class ConcatDatasetWithMeta(ConcatDataset):
    @property
    def meta(self):
        return self.datasets[0].meta  # 用第一个 LeRobotDataset 的 meta

    @property
    def num_episodes(self):
        return sum(getattr(ds, "num_episodes", 0) for ds in self.datasets)
def train_smolvla_balanced(
    # 数据集配置 - 新增：可以直接传入dataset对象
    human_dataset = None,  # ✨ 新增：直接传入human数据集
    robot_dataset = None,  # ✨ 新增：直接传入robot数据集
    
    # 原有参数（如果不传dataset，则用这些参数加载）
    human_repo_id: str = "your_username/egomimic-bowlplace-human-v3",
    robot_repo_id: str = "your_username/egomimic-bowlplace-robot-v3",
    data_root: str = "./lerobot_datasets",
    human_root: str = "./lerobot_datasets_unified/your_username/egomimic-bowlplace-human-v3",
    robot_root: str = "./lerobot_datasets_unified/your_username/egomimic-bowlplace-robot-v3",
    
    # 其他参数保持不变...
    pretrained_model: str = "lerobot/smolvla_base",
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    num_steps: int = 20000,
    warmup_steps: int = 1000,
    human_episodes: list = None,
    robot_episodes: list = None,
    output_dir: str = "./outputs/smolvla_balanced",
    save_freq: int = 1000,
    log_freq: int = 10,
    device: str = "cuda",
    num_workers: int = 4,
    grad_clip_norm: float = 1.0,
):
    """
    训练SmolVLA，使用平衡的human和robot数据
    
    可以通过两种方式提供数据：
    1. 传入 human_dataset 和 robot_dataset（优先）
    2. 传入 repo_id 和 root 让函数加载数据集
    """
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")
    
    # 1. 加载数据集
    logger.info("加载数据集...")
    
    # ✨ 新增：判断是否已经传入dataset
    if human_dataset is None:
        # 如果没有传入，则用原来的方式加载
        human_dataset = LeRobotDataset(
            human_repo_id,
            root=human_root,
            episodes=human_episodes,
        )
        logger.info(f"Human数据集: {len(human_dataset)} 帧, {human_dataset.num_episodes} episodes")
    else:
        logger.info(f"使用预加载的Human数据集: {len(human_dataset)} 帧")
    
    if robot_dataset is None:
        # 如果没有传入，则用原来的方式加载
        robot_dataset = LeRobotDataset(
            robot_repo_id,
            root=robot_root,
            episodes=robot_episodes,
        )
        logger.info(f"Robot数据集: {len(robot_dataset)} 帧, {robot_dataset.num_episodes} episodes")
    else:
        logger.info(f"使用预加载的Robot数据集: {len(robot_dataset)} 帧")
    
    # 合并数据集
    combined_dataset = CombinedHumanRobotDataset(human_dataset, robot_dataset)
    
    # 2. 加载预训练模型
    logger.info(f"加载预训练模型: {pretrained_model}")
    policy = SmolVLAPolicy.from_pretrained(pretrained_model)
    policy = policy.to(device)

    # 2.1 修改配置：让 tokenizer 统一 pad 到 max_length（避免 batch 内长度不一致）
    policy.config.pad_language_to = "max_length"
    logger.info(f"设置 pad_language_to = 'max_length' (原值: 'longest')")
    
    # 2.5. 修改配置以匹配数据集的图像键名
    logger.info("调整配置以匹配数据集图像键...")
    # 获取数据集中的实际图像键
    dataset_image_keys = [k for k in human_dataset.meta.features.keys() 
                        if k.startswith('observation.images')]
    logger.info(f"数据集图像键: {dataset_image_keys}")

    # 获取模型期望的图像键
    config_image_keys = list(policy.config.image_features.keys())
    logger.info(f"模型期望的图像键: {config_image_keys}")

    # 如果键名不匹配，需要更新配置
    if set(dataset_image_keys) != set(config_image_keys):
        # 创建新的 input_features，用数据集的键替换模型的键
        new_input_features = {}
        for key, feature in policy.config.input_features.items():
            if feature.type == FeatureType.VISUAL:
                # 用数据集的第一个图像键替换
                if dataset_image_keys:
                    new_key = dataset_image_keys[0]  # 假设只有一个相机
                    new_input_features[new_key] = feature
                    logger.info(f"映射图像特征: {key} -> {new_key}")
            else:
                new_input_features[key] = feature
        
        # 更新配置
        policy.config.input_features = new_input_features
        logger.info(f"更新后的图像特征: {list(policy.config.image_features.keys())}")



    # 3. 创建预处理器和后处理器
    logger.info("创建数据处理器...")


    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_model,
        dataset_stats=human_dataset.meta.stats,  # 使用human数据的stats
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    
    # 4. 配置delta_timestamps（用于temporal window）
    # SmolVLA通常需要历史观测
    delta_timestamps = None
    if hasattr(policy.config, 'observation_delta_indices'):
        fps = human_dataset.meta.fps
        delta_timestamps = {}
        for key in human_dataset.meta.features:
            if key.startswith('observation.images'):
                # 例如: [-1, 0] 表示前一帧和当前帧
                delta_timestamps[key] = [i / fps for i in policy.config.observation_delta_indices]
    
    
    if delta_timestamps:
        logger.info(f"配置delta_timestamps: {delta_timestamps}")
        # 重新创建数据集with delta_timestamps
        human_dataset = LeRobotDataset(
            human_repo_id,
            root=human_root,
            episodes=human_episodes,
            delta_timestamps=delta_timestamps,
        )
        robot_dataset = LeRobotDataset(
            robot_repo_id,
            root=robot_root,
            episodes=robot_episodes,
            delta_timestamps=delta_timestamps,
        )
        combined_dataset = CombinedHumanRobotDataset(human_dataset, robot_dataset)
    
    # 5. 创建平衡采样器
    sampler = BalancedHumanRobotSampler(
        human_dataset=human_dataset,
        robot_dataset=robot_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    
    # def collate_fn(batch):
    #     """自定义collate函数，过滤掉action_sequence（human和robot长度不同）"""
    #     # 移除 action_sequence
    #     for sample in batch:
    #         if 'action_sequence' in sample:
    #             del sample['action_sequence']
        
    #     # 使用默认的collate
    #     from torch.utils.data._utils.collate import default_collate
    #     return default_collate(batch)
    # def collate_fn(batch):
    #     """过滤掉action_sequence，并添加缺失的observation.state"""
    #     from lerobot.utils.constants import OBS_STATE
        
    #     for sample in batch:
    #         sample.pop('action_sequence', None)
    #         # 如果样本没有 state，添加一个全零的 state
    #         if OBS_STATE not in sample:
    #             sample[OBS_STATE] = torch.zeros(policy.config.max_state_dim, dtype=torch.float32)
        
    #     from torch.utils.data._utils.collate import default_collate
    #     return default_collate(batch)
    # def collate_fn(batch):
    #     """过滤action_sequence、padding样本，添加state"""
    #     # 1. 过滤掉 padded 样本（图像是 padding 的帧）
    #     filtered_batch = []
    #     for sample in batch:
    #         # 检查是否有 is_pad 标志
    #         is_pad_keys = [k for k in sample.keys() if k.endswith('_is_pad')]
    #         is_padded = False
    #         for key in is_pad_keys:
    #             if sample[key].item() if hasattr(sample[key], 'item') else sample[key]:
    #                 is_padded = True
    #                 break
            
    #         if not is_padded:
    #             filtered_batch.append(sample)
        
    #     # 如果过滤后为空，保留至少一个样本避免崩溃
    #     if len(filtered_batch) == 0:
    #         filtered_batch = batch[:1]
        
    #     # 2. 继续原来的处理
    #     for sample in filtered_batch:
    #         sample.pop("action_sequence", None)
    #         if "observation.state" not in sample:
    #             sample["observation.state"] = torch.zeros(1, dtype=torch.float32)
        
    #     from torch.utils.data._utils.collate import default_collate
    #     return default_collate(filtered_batch)
    def collate_fn(batch):
        """过滤action_sequence、非front图像，添加state"""
        # 1. 过滤样本和字段
        filtered_batch = []
        for sample in batch:
            sample.pop("action_sequence", None)
            
            # 删除所有非 front 的图像相关字段
            keys_to_remove = [k for k in sample.keys() 
                            if 'observation.images' in k and 'front_img_1' not in k]
            for key in keys_to_remove:
                del sample[key]
            
            # 添加 observation.state（如果没有）
            if "observation.state" not in sample:
                sample["observation.state"] = torch.zeros(1, dtype=torch.float32)
            
            filtered_batch.append(sample)
        
        from torch.utils.data._utils.collate import default_collate
        return default_collate(filtered_batch)

    # 6. 创建DataLoader
    dataloader = torch.utils.data.DataLoader(
        combined_dataset,
        batch_sampler=sampler,  # 注意：使用batch_sampler而不是sampler
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,  
    )
    
    # 7. 创建优化器和学习率调度器
    logger.info("配置优化器...")
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    
    # 学习率调度器（warmup + cosine decay）
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps
    )
    
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_steps - warmup_steps,
        eta_min=learning_rate * 0.01
    )
    
    lr_scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )
    
    # 8. 训练循环
    logger.info("开始训练...")
    logger.info(f"  总步数: {num_steps}")
    logger.info(f"  Batch大小: {batch_size} ({batch_size//2} human + {batch_size//2} robot)")
    logger.info(f"  学习率: {learning_rate}")
    logger.info(f"  Warmup步数: {warmup_steps}")
    
    policy.train()
    global_step = 0
    epoch = 0
    
    # 用于循环dataloader
    from itertools import cycle
    dataloader_iter = cycle(iter(dataloader))
    
    pbar = tqdm(total=num_steps, desc="Training")
    
    while global_step < num_steps:
        epoch += 1
        
        for batch in dataloader:
            # 移动数据到设备
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # 预处理
            batch = preprocessor(batch)
            
            # # === Debug: 检查 batch 的形状 ===
            # print("\n=== Batch shapes after preprocessor ===")
            # for key in batch.keys():
            #     if isinstance(batch[key], torch.Tensor):
            #         print(f"{key}: {batch[key].shape}")
            # print("=" * 50)

            # # 检查 language tokens 是否统一
            # if "observation.language.tokens" in batch:
            #     lang_tokens = batch["observation.language.tokens"]
            #     lang_masks = batch["observation.language.attention_mask"]
            #     print(f"Language tokens shape: {lang_tokens.shape}")
            #     print(f"Language masks shape: {lang_masks.shape}")
            #     print(f"Unique lengths in batch: {[lang_masks[i].sum().item() for i in range(min(4, len(lang_masks)))]}")
            # print("=" * 50)
            # # === End Debug ===
            # print(f"is_pad values in batch: {batch['observation.images.front_img_1_is_pad'].squeeze().tolist()[:10]}")

            # 扩展 action 到 chunk_size（SmolVLA 需要 [B, chunk_size, action_dim]）
            chunk_size = policy.config.chunk_size  # 50
            if batch["action"].ndim == 2:
                # [B, action_dim] -> [B, chunk_size, action_dim]
                batch["action"] = batch["action"].unsqueeze(1).expand(-1, chunk_size, -1).clone()
            # 前向传播
            loss, output_dict = policy.forward(batch)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
            
            # 优化器步进
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()
            
            # 记录
            if global_step % log_freq == 0:
                lr = optimizer.param_groups[0]['lr']
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{lr:.2e}',
                    'epoch': epoch
                })
                
                # 统计human/robot样本数
                if 'data_source' in batch:
                    human_count = (batch['data_source'] == 'human').sum().item()
                    robot_count = (batch['data_source'] == 'robot').sum().item()
                    logger.info(
                        f"Step {global_step}: loss={loss.item():.4f}, "
                        f"lr={lr:.2e}, human={human_count}, robot={robot_count}"
                    )
            
            pbar.update(1)
            
            # 保存检查点
            if (global_step + 1) % save_freq == 0:
                checkpoint_dir = output_dir / f"checkpoint-{global_step+1}"
                checkpoint_dir.mkdir(exist_ok=True)
                policy.save_pretrained(checkpoint_dir)
                logger.info(f"保存检查点到: {checkpoint_dir}")
            
            global_step += 1
            if global_step >= num_steps:
                break
    
    pbar.close()
    
    # 9. 保存最终模型
    final_dir = output_dir / "final"
    policy.save_pretrained(final_dir)
    preprocessor.save_pretrained(final_dir)
    postprocessor.save_pretrained(final_dir)
    logger.info(f"训练完成！最终模型保存到: {final_dir}")
    
    return policy

# 在 train_smolvla_balanced.py 中添加
def train_smolvla_multi_task(
    # 数据集配置 - 改为列表
    human_repo_ids: list = None,
    robot_repo_ids: list = None,
    data_root: str = "./lerobot_datasets_unified",
    
    # 模型配置
    pretrained_model: str = "lerobot/smolvla_base",
    
    # 训练配置 - 需要调整
    batch_size: int = 64,  # 必须是偶数！32 human + 32 robot
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    num_steps: int = 50000,  # ⚠️ 更多数据需要更多步数
    warmup_steps: int = 2000,  # ⚠️ 相应增加warmup
    
    # 其他配置
    output_dir: str = "./outputs/smolvla_all_tasks_balanced",
    save_freq: int = 1000,
    log_freq: int = 10,
    device: str = "cuda",
    num_workers: int = 4,
    grad_clip_norm: float = 1.0,
):

    """
    训练SmolVLA，使用多个任务的平衡human和robot数据
    """
    from torch.utils.data import ConcatDataset
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")
    
    # 1. 加载所有数据集并合并
    logger.info("加载多任务数据集...")
    
    all_combined_datasets = []
    
    for human_id, robot_id in zip(human_repo_ids, robot_repo_ids):
        task_name = human_id.split('-')[-2]  # 提取任务名称
        logger.info(f"加载任务: {task_name}")
        
        # Human数据集
        human_root = f"{data_root}/your_username/{human_id.split('/')[-1]}"
        human_dataset = LeRobotDataset(
            human_id,
            root=human_root,
        )
        logger.info(f"  Human数据集: {len(human_dataset)} 帧, {human_dataset.num_episodes} episodes")
        
        # Robot数据集
        robot_root = f"{data_root}/your_username/{robot_id.split('/')[-1]}"
        robot_dataset = LeRobotDataset(
            robot_id,
            root=robot_root,
        )
        logger.info(f"  Robot数据集: {len(robot_dataset)} 帧, {robot_dataset.num_episodes} episodes")
        
        # 合并human和robot
        combined = CombinedHumanRobotDataset(human_dataset, robot_dataset)
        all_combined_datasets.append(combined)
    
    # 合并所有任务的数据集
    final_dataset = ConcatDataset(all_combined_datasets)
    logger.info(f"总计数据: {len(final_dataset)} 帧")
    
    # 2. 创建DataLoader（使用第一个combined dataset的sampler模式）
    from torch.utils.data import DataLoader
    sampler = BalancedHumanRobotSampler(
        all_combined_datasets[0].human_dataset,
        all_combined_datasets[0].robot_dataset,
        # 注意：这里的sampler只对第一个dataset正确，对于真正的多任务需要更复杂的sampler
    )
    
    # ⚠️ 这里有个问题：BalancedHumanRobotSampler 需要修改来支持多数据集
    # 暂时我们可以用简单的方式：直接用final_dataset，不用特殊sampler
    
    dataloader = DataLoader(
        final_dataset,
        batch_size=batch_size,
        shuffle=True,  # 简单shuffle
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    # 3. 加载模型（与原来相同）
    logger.info(f"加载预训练模型: {pretrained_model}")
    policy = SmolVLAPolicy.from_pretrained(pretrained_model)
    policy = policy.to(device)
    policy.config.pad_language_to = "max_length"
    
    # 2.5. 修改配置以匹配数据集的图像键名
    logger.info("调整配置以匹配数据集图像键...")
    # 获取数据集中的实际图像键
    dataset_image_keys = [k for k in human_dataset.meta.features.keys() 
                        if k.startswith('observation.images')]
    logger.info(f"数据集图像键: {dataset_image_keys}")

    # 获取模型期望的图像键
    config_image_keys = list(policy.config.image_features.keys())
    logger.info(f"模型期望的图像键: {config_image_keys}")

    # 如果键名不匹配，需要更新配置
    if set(dataset_image_keys) != set(config_image_keys):
        # 创建新的 input_features，用数据集的键替换模型的键
        new_input_features = {}
        for key, feature in policy.config.input_features.items():
            if feature.type == FeatureType.VISUAL:
                # 用数据集的第一个图像键替换
                if dataset_image_keys:
                    new_key = dataset_image_keys[0]  # 假设只有一个相机
                    new_input_features[new_key] = feature
                    logger.info(f"映射图像特征: {key} -> {new_key}")
            else:
                new_input_features[key] = feature
        
        # 更新配置
        policy.config.input_features = new_input_features
        logger.info(f"更新后的图像特征: {list(policy.config.image_features.keys())}")



    # 3. 创建预处理器和后处理器
    logger.info("创建数据处理器...")


    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_model,
        dataset_stats=human_dataset.meta.stats,  # 使用human数据的stats
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    
    # 4. 配置delta_timestamps（用于temporal window）
    # SmolVLA通常需要历史观测
    delta_timestamps = None
    if hasattr(policy.config, 'observation_delta_indices'):
        fps = human_dataset.meta.fps
        delta_timestamps = {}
        for key in human_dataset.meta.features:
            if key.startswith('observation.images'):
                # 例如: [-1, 0] 表示前一帧和当前帧
                delta_timestamps[key] = [i / fps for i in policy.config.observation_delta_indices]
    
    if delta_timestamps:
        logger.info(f"配置delta_timestamps: {delta_timestamps}")
        # 重新创建数据集with delta_timestamps
        human_dataset = LeRobotDataset(
            human_repo_id,
            root=human_root,
            episodes=human_episodes,
            delta_timestamps=delta_timestamps,
        )
        robot_dataset = LeRobotDataset(
            robot_repo_id,
            root=robot_root,
            episodes=robot_episodes,
            delta_timestamps=delta_timestamps,
        )
        combined_dataset = CombinedHumanRobotDataset(human_dataset, robot_dataset)
    
    # 5. 创建平衡采样器
    sampler = BalancedHumanRobotSampler(
        human_dataset=human_dataset,
        robot_dataset=robot_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    
    # def collate_fn(batch):
    #     """自定义collate函数，过滤掉action_sequence（human和robot长度不同）"""
    #     # 移除 action_sequence
    #     for sample in batch:
    #         if 'action_sequence' in sample:
    #             del sample['action_sequence']
        
    #     # 使用默认的collate
    #     from torch.utils.data._utils.collate import default_collate
    #     return default_collate(batch)
    # def collate_fn(batch):
    #     """过滤掉action_sequence，并添加缺失的observation.state"""
    #     from lerobot.utils.constants import OBS_STATE
        
    #     for sample in batch:
    #         sample.pop('action_sequence', None)
    #         # 如果样本没有 state，添加一个全零的 state
    #         if OBS_STATE not in sample:
    #             sample[OBS_STATE] = torch.zeros(policy.config.max_state_dim, dtype=torch.float32)
        
    #     from torch.utils.data._utils.collate import default_collate
    #     return default_collate(batch)
    # def collate_fn(batch):
    #     """过滤action_sequence、padding样本，添加state"""
    #     # 1. 过滤掉 padded 样本（图像是 padding 的帧）
    #     filtered_batch = []
    #     for sample in batch:
    #         # 检查是否有 is_pad 标志
    #         is_pad_keys = [k for k in sample.keys() if k.endswith('_is_pad')]
    #         is_padded = False
    #         for key in is_pad_keys:
    #             if sample[key].item() if hasattr(sample[key], 'item') else sample[key]:
    #                 is_padded = True
    #                 break
            
    #         if not is_padded:
    #             filtered_batch.append(sample)
        
    #     # 如果过滤后为空，保留至少一个样本避免崩溃
    #     if len(filtered_batch) == 0:
    #         filtered_batch = batch[:1]
        
    #     # 2. 继续原来的处理
    #     for sample in filtered_batch:
    #         sample.pop("action_sequence", None)
    #         if "observation.state" not in sample:
    #             sample["observation.state"] = torch.zeros(1, dtype=torch.float32)
        
    #     from torch.utils.data._utils.collate import default_collate
    #     return default_collate(filtered_batch)
    def collate_fn(batch):
        """过滤action_sequence、非front图像，添加state"""
        # 1. 过滤样本和字段
        filtered_batch = []
        for sample in batch:
            sample.pop("action_sequence", None)
            
            # 删除所有非 front 的图像相关字段
            keys_to_remove = [k for k in sample.keys() 
                            if 'observation.images' in k and 'front_img_1' not in k]
            for key in keys_to_remove:
                del sample[key]
            
            # 添加 observation.state（如果没有）
            if "observation.state" not in sample:
                sample["observation.state"] = torch.zeros(1, dtype=torch.float32)
            
            filtered_batch.append(sample)
        
        from torch.utils.data._utils.collate import default_collate
        return default_collate(filtered_batch)

    # 6. 创建DataLoader
    dataloader = torch.utils.data.DataLoader(
        combined_dataset,
        batch_sampler=sampler,  # 注意：使用batch_sampler而不是sampler
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,  
    )
    
    # 7. 创建优化器和学习率调度器
    logger.info("配置优化器...")
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    
    # 学习率调度器（warmup + cosine decay）
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps
    )
    
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_steps - warmup_steps,
        eta_min=learning_rate * 0.01
    )
    
    lr_scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )
    
    # 8. 训练循环
    logger.info("开始训练...")
    logger.info(f"  总步数: {num_steps}")
    logger.info(f"  Batch大小: {batch_size} ({batch_size//2} human + {batch_size//2} robot)")
    logger.info(f"  学习率: {learning_rate}")
    logger.info(f"  Warmup步数: {warmup_steps}")
    
    policy.train()
    global_step = 0
    epoch = 0
    
    # 用于循环dataloader
    from itertools import cycle
    dataloader_iter = cycle(iter(dataloader))
    
    pbar = tqdm(total=num_steps, desc="Training")
    
    while global_step < num_steps:
        epoch += 1
        
        for batch in dataloader:
            # 移动数据到设备
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # 预处理
            batch = preprocessor(batch)
            
            # # === Debug: 检查 batch 的形状 ===
            # print("\n=== Batch shapes after preprocessor ===")
            # for key in batch.keys():
            #     if isinstance(batch[key], torch.Tensor):
            #         print(f"{key}: {batch[key].shape}")
            # print("=" * 50)

            # # 检查 language tokens 是否统一
            # if "observation.language.tokens" in batch:
            #     lang_tokens = batch["observation.language.tokens"]
            #     lang_masks = batch["observation.language.attention_mask"]
            #     print(f"Language tokens shape: {lang_tokens.shape}")
            #     print(f"Language masks shape: {lang_masks.shape}")
            #     print(f"Unique lengths in batch: {[lang_masks[i].sum().item() for i in range(min(4, len(lang_masks)))]}")
            # print("=" * 50)
            # # === End Debug ===
            # print(f"is_pad values in batch: {batch['observation.images.front_img_1_is_pad'].squeeze().tolist()[:10]}")

            # 扩展 action 到 chunk_size（SmolVLA 需要 [B, chunk_size, action_dim]）
            chunk_size = policy.config.chunk_size  # 50
            if batch["action"].ndim == 2:
                # [B, action_dim] -> [B, chunk_size, action_dim]
                batch["action"] = batch["action"].unsqueeze(1).expand(-1, chunk_size, -1).clone()
            # 前向传播
            loss, output_dict = policy.forward(batch)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
            
            # 优化器步进
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()
            
            # 记录
            if global_step % log_freq == 0:
                lr = optimizer.param_groups[0]['lr']
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{lr:.2e}',
                    'epoch': epoch
                })
                
                # 统计human/robot样本数
                if 'data_source' in batch:
                    human_count = (batch['data_source'] == 'human').sum().item()
                    robot_count = (batch['data_source'] == 'robot').sum().item()
                    logger.info(
                        f"Step {global_step}: loss={loss.item():.4f}, "
                        f"lr={lr:.2e}, human={human_count}, robot={robot_count}"
                    )
            
            pbar.update(1)
            
            # 保存检查点
            if (global_step + 1) % save_freq == 0:
                checkpoint_dir = output_dir / f"checkpoint-{global_step+1}"
                checkpoint_dir.mkdir(exist_ok=True)
                policy.save_pretrained(checkpoint_dir)
                logger.info(f"保存检查点到: {checkpoint_dir}")
            
            global_step += 1
            if global_step >= num_steps:
                break
    
    pbar.close()
    
    # 9. 保存最终模型
    final_dir = output_dir / "final"
    policy.save_pretrained(final_dir)
    preprocessor.save_pretrained(final_dir)
    postprocessor.save_pretrained(final_dir)
    logger.info(f"训练完成！最终模型保存到: {final_dir}")
    
    return policy


if __name__ == "__main__":
    from torch.utils.data import ConcatDataset
    
    # ========================================
    # 方案B：加载所有任务的数据并合并
    # ========================================
    
    logger.info("=" * 80)
    logger.info("开始加载多任务数据集")
    logger.info("=" * 80)
    
    # 定义所有任务
    tasks = ["bowlplace", "groceries", "smallclothfold"]
    
    # 存储所有human和robot数据集
    all_human_datasets = []
    all_robot_datasets = []
    
    # 遍历每个任务，加载数据
    for task in tasks:
        logger.info(f"\n加载任务: {task}")
        logger.info("-" * 40)
        
        # Human数据集
        human_repo_id = f"your_username/egomimic-{task}-human-v3"
        human_root = f"./lerobot_datasets_unified/your_username/egomimic-{task}-human-v3"
        
        human_ds = LeRobotDataset(
            human_repo_id,
            root=human_root,
        )
        logger.info(f"  ✓ Human数据集: {len(human_ds)} 帧, {human_ds.num_episodes} episodes")
        all_human_datasets.append(human_ds)
        
        # Robot数据集
        robot_repo_id = f"your_username/egomimic-{task}-robot-v3"
        robot_root = f"./lerobot_datasets_unified/your_username/egomimic-{task}-robot-v3"
        
        robot_ds = LeRobotDataset(
            robot_repo_id,
            root=robot_root,
        )
        logger.info(f"  ✓ Robot数据集: {len(robot_ds)} 帧, {robot_ds.num_episodes} episodes")
        all_robot_datasets.append(robot_ds)
    
    # 合并所有human和robot数据集
    logger.info("\n" + "=" * 80)
    logger.info("合并所有任务的数据集")
    logger.info("=" * 80)
    
    # combined_human = ConcatDataset(all_human_datasets)
    # combined_robot = ConcatDataset(all_robot_datasets)
    combined_human = ConcatDatasetWithMeta(all_human_datasets)
    combined_robot = ConcatDatasetWithMeta(all_robot_datasets)
    total_human_frames = sum(len(ds) for ds in all_human_datasets)
    total_robot_frames = sum(len(ds) for ds in all_robot_datasets)
    
    logger.info(f"合并后的Human数据: {total_human_frames} 帧")
    logger.info(f"合并后的Robot数据: {total_robot_frames} 帧")
    logger.info(f"总计: {total_human_frames + total_robot_frames} 帧")
    
    # 开始训练
    logger.info("\n" + "=" * 80)
    logger.info("开始训练")
    logger.info("=" * 80)
    
    policy = train_smolvla_balanced(
        # ✨ 直接传入合并后的数据集
        human_dataset=combined_human,
        robot_dataset=combined_robot,
        
        # 模型和训练配置
        pretrained_model="/media/duzt/88B8CD0A191F3702/smolvla",
        batch_size=64,  # 保持64，或根据GPU调整
        learning_rate=1e-4,  # 可以保持不变
        
        # ⚠️ 重要：多任务需要更多训练步数
        num_steps=20000,  # 从20000增加到60000（3倍）
        warmup_steps=1000,  # 从1000增加到2000
        
        # 输出配置
        output_dir="./outputs/smolvla_all_tasks_balanced",
        save_freq=2000,  # 从1000增加到2000
        log_freq=10,
        
        # 其他配置
        device="cuda",
        num_workers=4,
        grad_clip_norm=1.0,
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("训练完成！")
    logger.info("=" * 80)

# if __name__ == "__main__":
#     # 示例：训练bowlplace任务
#     policy = train_smolvla_balanced(
#         human_repo_id="your_username/egomimic-bowlplace-human-v3", #我靠我做数据的时候用的就是your_username，忘了改了
#         robot_repo_id="your_username/egomimic-bowlplace-robot-v3",
#         data_root="./lerobot_datasets_unified",
#         human_root="./lerobot_datasets_unified/your_username/egomimic-bowlplace-human-v3",
#         robot_root="./lerobot_datasets_unified/your_username/egomimic-bowlplace-robot-v3",
#         pretrained_model="/media/duzt/88B8CD0A191F3702/smolvla",
#         batch_size=64,  # 32 human + 32 robot
#         learning_rate=1e-4,
#         num_steps=20000,
#         warmup_steps=1000,
#         # 可选：只使用部分episodes进行快速测试
#         # human_episodes=[0, 1, 2, 3, 4],
#         # robot_episodes=[0, 1],
#         output_dir="./outputs/smolvla_bowlplace_balanced",
#         device="cuda",
#         num_workers=4,
#     )


    # policy = train_smolvla_multi_task(
    #     human_repo_ids=[
    #         "your_username/egomimic-bowlplace-human-v3",
    #         "your_username/egomimic-groceries-human-v3",
    #         "your_username/egomimic-smallclothfold-human-v3",
    #     ],
    #     robot_repo_ids=[
    #         "your_username/egomimic-bowlplace-robot-v3",
    #         "your_username/egomimic-groceries-robot-v3",
    #         "your_username/egomimic-smallclothfold-robot-v3",
    #     ],
    #     data_root="./lerobot_datasets",
    #     pretrained_model="lerobot/smolvla_base",
    #     batch_size=64,  # 32 human + 32 robot
    #     learning_rate=1e-4,
    #     num_steps=50000,  # 更多数据需要更多步数
    #     output_dir="./outputs/smolvla_all_tasks_balanced",
    #     device="cuda",
    # )

# mv lerobot_datasets/bowlplace_human/your_username/egomimic-bowlplace-human-v3 lerobot_datasets_unified/your_username/
   

# mv lerobot_datasets/bowlplace_robot/your_username/egomimic-bowlplace-robot-v3 \
#    lerobot_datasets_unified/your_username/

# mv lerobot_datasets/groceries_human/your_username/egomimic-groceries-human-v3 \
#    lerobot_datasets_unified/your_username/

# mv lerobot_datasets/groceries_robot/your_username/egomimic-groceries-robot-v3 \
#    lerobot_datasets_unified/your_username/


# mv lerobot_datasets/smallclothfold_human/your_username/egomimic-smallclothfold-human-v3 \
#    lerobot_datasets_unified/your_username/

# mv lerobot_datasets/smallclothfold_robot/your_username/egomimic-smallclothfold-robot-v3 \
#    lerobot_datasets_unified/your_username/