"""
使用 LeRobot 数据加载方式分析 SmolVLA 的 vision embeddings
"""

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from pathlib import Path
import logging
from typing import Dict, List
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
from lerobot.policies.factory import make_pre_post_processors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==================== 配置 ====================
LEROBOT_DATA_ROOT = Path("./lerobot_datasets")
HUMAN_REPO_ID = "duzetao/egomimic-all-human-v3"
ROBOT_REPO_ID = "duzetao/egomimic-all-robot-v3"
HUMAN_ROOT = LEROBOT_DATA_ROOT / "duzetao" / "egomimic-all-human-v3"
ROBOT_ROOT = LEROBOT_DATA_ROOT / "duzetao" / "egomimic-all-robot-v3"
TEST_EPISODES_FILE = Path("./outputs/smolvla_all_balanced/test_episodes.json")

OUTPUT_DIR = Path("./human_robot_alignment_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

MODELS_TO_TEST = {
    "smolvla_pretrained": "/media/duzt/88B8CD0A191F3702/smolvla",
    "smolvla_trained": "./outputs/smolvla_all_balanced/final",
}

NUM_SAMPLES = 1000  # 每个数据集采样的样本数
BATCH_SIZE = 8


def create_dataset_and_preprocessor(
    repo_id: str,
    root: str,
    episodes: List[int],
    policy: SmolVLAPolicy,
    pretrained_model_path: str,
):
    """
    创建与训练时完全一致的数据集和预处理器
    """
    # 构建 delta_timestamps（与训练代码一致）
    fps = 30  # 假设 fps=30，如果不同请修改
    chunk_size = policy.config.chunk_size  # 50
    
    delta_timestamps = {}
    # 图像：前一帧 + 当前帧
    delta_timestamps["observation.images.front_img_1"] = [-1 / fps, 0.0]
    # Action：当前帧 + 未来49帧
    delta_timestamps["action"] = [i / fps for i in range(chunk_size)]
    
    # 创建数据集
    dataset = LeRobotDataset(
        repo_id,
        root=root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
    )
    
    # 创建预处理器
    preprocessor, _ = make_pre_post_processors(
        policy.config,
        pretrained_model_path,
        dataset_stats=dataset.meta.stats,
        # dataset_stats=human_dataset.meta.stats,  # 只用 human 的 stats
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    
    return dataset, preprocessor


def collate_fn(batch):
    """与训练代码一致的 collate 函数"""
    filtered_batch = []
    for sample in batch:
        sample.pop("action_sequence", None)
        
        # 删除非 front 的图像
        keys_to_remove = [k for k in sample.keys() 
                        if 'observation.images' in k and 'front_img_1' not in k]
        for key in keys_to_remove:
            del sample[key]
        
        # 添加 observation.state
        if "observation.state" not in sample:
            sample["observation.state"] = torch.zeros(6, dtype=torch.float32)
        
        filtered_batch.append(sample)
    
    from torch.utils.data._utils.collate import default_collate
    return default_collate(filtered_batch)


# def extract_vision_embeddings_from_batch(
#     policy: SmolVLAPolicy,
#     batch: dict,
#     device: str = "cuda",
# ) -> torch.Tensor:
    """
    从预处理后的 batch 中提取经过 VLM Transformer 处理的 vision embeddings
    
    这里复用 policy.model 内部的逻辑，但只运行到获取 prefix_out
    """
    import torch.nn.functional as F    
    model = policy.model
    config = policy.config
    
    # 获取模型期望的图像尺寸
    if hasattr(config, 'resize_imgs_with_padding') and config.resize_imgs_with_padding:
        target_h, target_w = config.resize_imgs_with_padding
    else:
        target_h, target_w = 512, 512  # SmolVLA 默认值

    with torch.no_grad():
        # 1. 准备输入（与 VLAFlowMatching.forward 一致）
        # 获取图像
        images = []
        img_masks = []
        for key in config.image_features:
            img = batch[key]
            # 处理时间维度：取最后一帧（当前帧）
            if img.ndim == 5:  # (B, T, C, H, W)
                img = img[:, -1]  # 取最后一帧
            # ===== 关键：确保图像尺寸正确 =====
            if img.shape[-2:] != (target_h, target_w):
                img = F.interpolate(
                    img, 
                    size=(target_h, target_w), 
                    mode='bilinear', 
                    align_corners=False
                )
            # ===== 尺寸处理结束 =====
            images.append(img)
            
            # 图像 mask
            mask_key = f"{key}_is_pad"
            if mask_key in batch:
                mask = batch[mask_key]
                if mask.ndim == 2:  # (B, T)
                    mask = mask[:, -1]  # 取最后一帧
                img_masks.append(~mask)  # is_pad -> is_valid
            else:
                img_masks.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))
        
        # 2. 获取 language tokens
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"].bool()
        
        # 3. 获取 state
        state = batch["observation.state"]
        if state.ndim == 3:  # (B, T, D)
            state = state[:, -1]  # 取最后一帧
        
        # Pad state 到 max_state_dim
        if state.shape[-1] < config.max_state_dim:
            padding = torch.zeros(
                state.shape[0], config.max_state_dim - state.shape[-1],
                device=device, dtype=state.dtype
            )
            state = torch.cat([state, padding], dim=-1)
        
        # 4. 调用 embed_prefix
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images=images,
            img_masks=img_masks,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            state=state,
        )
        
        # 5. 创建 dummy suffix（我们只需要 prefix_out）
        batch_size = prefix_embs.shape[0]
        # 使用 chunk_size=1 的 dummy actions，减少计算
        dummy_actions = torch.zeros(batch_size, 1, config.max_action_dim, device=device)
        dummy_time = torch.zeros(batch_size, device=device)
        
        suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(
            dummy_actions, dummy_time
        )
        
        # 6. 拼接 masks
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        
        # 7. Forward 通过 VLM
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        
        (prefix_out, suffix_out), _ = model.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        
        # 8. 提取 vision tokens
        # 先计算 vision tokens 的数量
        # embed_image 返回的 shape 是 (B, num_patches, hidden_dim)
        with torch.no_grad():
            sample_img = images[0][:1]  # 取一张图计算 patch 数量
            vision_emb_sample = model.vlm_with_expert.embed_image(sample_img)
            num_vision_patches = vision_emb_sample.shape[1]
        
        # 计算偏移（如果有特殊 tokens）
        offset = 1 if config.add_image_special_tokens else 0
        
        # 提取 vision tokens
        vision_embeds = prefix_out[:, offset:offset + num_vision_patches, :]
        vision_embeds = vision_embeds.to(torch.float32)
        
        return vision_embeds

def extract_vision_embeddings_from_batch(
    policy: SmolVLAPolicy,
    batch: dict,
    device: str = "cuda",
) -> torch.Tensor:
    """
    从预处理后的 batch 中提取经过 VLM Transformer 处理的 vision embeddings
    """
    import torch.nn.functional as F
    
    model = policy.model
    config = policy.config
    
    # 获取模型期望的图像尺寸
    if hasattr(config, 'resize_imgs_with_padding') and config.resize_imgs_with_padding:
        target_h, target_w = config.resize_imgs_with_padding
    else:
        target_h, target_w = 512, 512  # SmolVLA 默认值
    
    with torch.no_grad():
        # 1. 准备输入 - 修复：使用 batch 中实际存在的图像键
        images = []
        img_masks = []
        
        # 先找到 batch 中实际存在的图像键
        batch_image_keys = [k for k in batch.keys() if k.startswith('observation.images.') and not k.endswith('_is_pad')]
        
        if not batch_image_keys:
            raise ValueError(f"No image keys found in batch. Available keys: {list(batch.keys())}")
        
        # 使用第一个找到的图像键（或者匹配 config 中的键）
        image_key = None
        for key in config.image_features:
            if key in batch_image_keys:
                image_key = key
                break
        
        if image_key is None:
            # 如果配置中的键不存在，使用 batch 中的第一个
            image_key = batch_image_keys[0]
            logger.warning(f"Config image key not found in batch, using {image_key} instead")
        
        img = batch[image_key]
        # 处理时间维度：取最后一帧（当前帧）
        if img.ndim == 5:  # (B, T, C, H, W)
            img = img[:, -1]  # 取最后一帧
        
        # 确保图像尺寸正确
        if img.shape[-2:] != (target_h, target_w):
            img = F.interpolate(
                img, 
                size=(target_h, target_w), 
                mode='bilinear', 
                align_corners=False
            )
        images.append(img)
        
        # 图像 mask
        mask_key = f"{image_key}_is_pad"
        if mask_key in batch:
            mask = batch[mask_key]
            if mask.ndim == 2:  # (B, T)
                mask = mask[:, -1]  # 取最后一帧
            img_masks.append(~mask)  # is_pad -> is_valid
        else:
            img_masks.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))
        
        # 2. 获取 language tokens
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"].bool()
        
        # 3. 获取 state
        state = batch["observation.state"]
        if state.ndim == 3:  # (B, T, D)
            state = state[:, -1]  # 取最后一帧
        
        # Pad state 到 max_state_dim
        if state.shape[-1] < config.max_state_dim:
            padding = torch.zeros(
                state.shape[0], config.max_state_dim - state.shape[-1],
                device=device, dtype=state.dtype
            )
            state = torch.cat([state, padding], dim=-1)
        
        # 4. 调用 embed_prefix
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images=images,
            img_masks=img_masks,
            lang_tokens=lang_tokens,
            lang_masks=lang_masks,
            state=state,
        )
        
        # 5. 创建 dummy suffix - 修复：确保 att_masks 和 pad_masks 长度一致
        # batch_size = prefix_embs.shape[0]
        # # 使用 chunk_size=1 的 dummy actions
        # dummy_actions = torch.zeros(batch_size, 1, config.max_action_dim, device=device)
        # dummy_time = torch.zeros(batch_size, device=device)
        
        # suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(
        #     dummy_actions, dummy_time
        # )
        actions = batch["action"]
        # action 的形状应该是 (B, chunk_size, action_dim)，例如 (B, 50, 32)
        # 如果只有 2 维，说明没有时间维度，需要检查
        if actions.ndim == 2:
            # 如果只有 (B, action_dim)，说明 delta_timestamps 配置可能有问题
            # 但我们还是可以用它，只是需要 unsqueeze
            logger.warning(f"Action shape is {actions.shape}, expected (B, chunk_size, action_dim)")
            actions = actions.unsqueeze(1)  # (B, 1, action_dim)
        
        # Pad action 到 max_action_dim（如果需要）
        if actions.shape[-1] < config.max_action_dim:
            padding = torch.zeros(
                actions.shape[0], actions.shape[1], config.max_action_dim - actions.shape[-1],
                device=device, dtype=actions.dtype
            )
            actions = torch.cat([actions, padding], dim=-1)
        
        # 创建 dummy time（因为训练时 time 是随机采样的，这里我们用 0）
        # 或者可以从 batch 中获取，如果有的话
        if "time" in batch:
            time = batch["time"]
        else:
            # 使用均匀分布的时间，模拟训练时的采样
            time = torch.rand(BATCH_SIZE, device=device)  # [0, 1)
        
        suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(
            actions, time
        )


        # # ===== 关键修复：确保 att_masks 和 pad_masks 长度一致 =====
        # # embed_suffix 返回的 att_masks 长度是 chunk_size，但 pad_masks 长度是实际的 action tokens 数量
        # # 我们需要手动调整 att_masks 的长度，使其与 pad_masks 一致
        # suffix_pad_len = suffix_pad_masks.shape[1]
        # suffix_att_len = suffix_att_masks.shape[1]
        
        # if suffix_att_len != suffix_pad_len:
        #     # 如果长度不一致，截断或填充 att_masks
        #     if suffix_att_len > suffix_pad_len:
        #         # 截断到 pad_masks 的长度
        #         suffix_att_masks = suffix_att_masks[:, :suffix_pad_len]
        #     else:
        #         # 填充到 pad_masks 的长度（用 1 填充，表示不能 attention）
        #         pad_len = suffix_pad_len - suffix_att_len
        #         att_pad = torch.ones(batch_size, pad_len, dtype=suffix_att_masks.dtype, device=device)
        #         suffix_att_masks = torch.cat([suffix_att_masks, att_pad], dim=1)
        # # ===== 修复结束 =====
        
        # 6. 拼接 masks
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        
        # 验证长度一致
        assert pad_masks.shape[1] == att_masks.shape[1], \
            f"pad_masks length ({pad_masks.shape[1]}) != att_masks length ({att_masks.shape[1]})"
        
        # 7. Forward 通过 VLM
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        
        (prefix_out, suffix_out), _ = model.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        
        # 8. 提取 vision tokens
        # 先计算 vision tokens 的数量
        with torch.no_grad():
            sample_img = images[0][:1]  # 取一张图计算 patch 数量
            vision_emb_sample = model.vlm_with_expert.embed_image(sample_img)
            num_vision_patches = vision_emb_sample.shape[1]
        
        # 计算偏移（如果有特殊 tokens）
        offset = 1 if config.add_image_special_tokens else 0
        
        # 提取 vision tokens
        vision_embeds = prefix_out[:, offset:offset + num_vision_patches, :]
        vision_embeds = vision_embeds.to(torch.float32)
        
        return vision_embeds

def extract_all_embeddings(
    policy: SmolVLAPolicy,
    dataset: LeRobotDataset,
    preprocessor,
    num_samples: int,
    batch_size: int,
    device: str = "cuda",
) -> np.ndarray:
    """
    从数据集中提取所有 vision embeddings
    """
    # 随机采样
    if len(dataset) > num_samples:
        indices = np.random.choice(len(dataset), num_samples, replace=False)
    else:
        indices = np.arange(len(dataset))
    
    # 创建 DataLoader
    sampler = torch.utils.data.SubsetRandomSampler(indices)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,  # 避免多进程问题
        collate_fn=collate_fn,
    )
    
    all_embeddings = []
    
    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        # 移动到设备
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                for k, v in batch.items()}
        
        # 预处理
        batch = preprocessor(batch)
        
        # 提取 embeddings
        embeddings = extract_vision_embeddings_from_batch(policy, batch, device)
        all_embeddings.append(embeddings.cpu().numpy())
    
    all_embeddings = np.concatenate(all_embeddings, axis=0)
    logger.info(f"Extracted embeddings shape: {all_embeddings.shape}")
    
    return all_embeddings


def compute_mean_pooled_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """对 vision tokens 进行 mean pooling"""
    return embeddings.mean(axis=1)


def visualize_tsne(
    human_embeddings: np.ndarray,
    robot_embeddings: np.ndarray,
    model_name: str,
    output_path: Path,
    perplexity: int = 30,
    n_iter: int = 1000
):
    """t-SNE 可视化"""
    logger.info(f"Running t-SNE for {model_name}...")
    
    all_embeddings = np.concatenate([human_embeddings, robot_embeddings], axis=0)
    labels = np.array(['Human'] * len(human_embeddings) + ['Robot'] * len(robot_embeddings))
    
    # 调整 perplexity
    perplexity = min(perplexity, len(all_embeddings) // 4)
    
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter, random_state=42)
    embeddings_2d = tsne.fit_transform(all_embeddings)
    
    plt.figure(figsize=(12, 10))
    
    human_mask = labels == 'Human'
    robot_mask = labels == 'Robot'
    
    plt.scatter(embeddings_2d[human_mask, 0], embeddings_2d[human_mask, 1],
                c='blue', label='Human', alpha=0.6, s=50)
    plt.scatter(embeddings_2d[robot_mask, 0], embeddings_2d[robot_mask, 1],
                c='red', label='Robot', alpha=0.6, s=50)
    
    plt.title(f't-SNE: Vision Embeddings from VLM Output\n{model_name}', fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved t-SNE plot to {output_path}")
    plt.close()


def compute_alignment_metrics(
    human_embeddings: np.ndarray,
    robot_embeddings: np.ndarray
) -> Dict[str, float]:
    """计算对齐度量"""
    from scipy.spatial.distance import cdist
    
    distances = cdist(human_embeddings, robot_embeddings, metric='cosine')
    human_to_robot_min_dist = distances.min(axis=1).mean()
    robot_to_human_min_dist = distances.min(axis=0).mean()
    
    human_center = human_embeddings.mean(axis=0)
    robot_center = robot_embeddings.mean(axis=0)
    center_distance = np.linalg.norm(human_center - robot_center)
    
    human_center_norm = human_center / np.linalg.norm(human_center)
    robot_center_norm = robot_center / np.linalg.norm(robot_center)
    center_cosine_sim = np.dot(human_center_norm, robot_center_norm)
    
    pairwise_dist = distances.mean()
    
    return {
        "human_to_robot_avg_dist": float(human_to_robot_min_dist),
        "robot_to_human_avg_dist": float(robot_to_human_min_dist),
        "center_l2_distance": float(center_distance),
        "center_cosine_similarity": float(center_cosine_sim),
        "pairwise_cosine_distance": float(pairwise_dist),
    }


def main():
    """主函数"""
    np.random.seed(42)
    torch.manual_seed(42)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 加载测试集 episodes
    with open(TEST_EPISODES_FILE) as f:
        test_episodes_info = json.load(f)
    
    human_test_episodes = test_episodes_info["human_test_episodes"]
    robot_test_episodes = test_episodes_info["robot_test_episodes"]
    
    logger.info(f"Human test episodes: {len(human_test_episodes)}")
    logger.info(f"Robot test episodes: {len(robot_test_episodes)}")
    
    all_metrics = {}
    
    for model_name, model_path in MODELS_TO_TEST.items():
        logger.info("=" * 80)
        logger.info(f"Analyzing {model_name}")
        logger.info("=" * 80)
        
        try:
            # 1. 加载模型
            logger.info(f"Loading model from {model_path}...")
            policy = SmolVLAPolicy.from_pretrained(model_path)
            policy = policy.to(device)
            policy.eval()
            
            # 设置 tokenizer padding（与训练一致）
            policy.config.pad_language_to = "max_length"
            
            # 2. 创建数据集和预处理器
            logger.info("Creating human dataset...")
            human_dataset, human_preprocessor = create_dataset_and_preprocessor(
                HUMAN_REPO_ID,
                str(HUMAN_ROOT),
                human_test_episodes,
                policy,
                model_path,
            )
            
            logger.info("Creating robot dataset...")
            robot_dataset, robot_preprocessor = create_dataset_and_preprocessor(
                ROBOT_REPO_ID,
                str(ROBOT_ROOT),
                robot_test_episodes,
                policy,
                model_path,
            )
            
            # 3. 提取 embeddings
            logger.info("Extracting human embeddings...")
            human_embeddings = extract_all_embeddings(
                policy, human_dataset, human_preprocessor,
                NUM_SAMPLES, BATCH_SIZE, device
            )
            
            logger.info("Extracting robot embeddings...")
            robot_embeddings = extract_all_embeddings(
                policy, robot_dataset, robot_preprocessor,
                NUM_SAMPLES, BATCH_SIZE, device
            )
            
            # 4. Mean pooling
            human_pooled = compute_mean_pooled_embeddings(human_embeddings)
            robot_pooled = compute_mean_pooled_embeddings(robot_embeddings)
            
            # 5. 计算度量
            metrics = compute_alignment_metrics(human_pooled, robot_pooled)
            all_metrics[model_name] = metrics
            
            logger.info(f"Alignment metrics for {model_name}:")
            for key, value in metrics.items():
                logger.info(f"  {key}: {value:.4f}")
            
            # 6. t-SNE 可视化
            visualize_tsne(
                human_pooled,
                robot_pooled,
                model_name=model_name.upper(),
                output_path=OUTPUT_DIR / f"tsne_{model_name}_vlm_output.png"
            )
            
            # 7. 保存 embeddings
            np.savez(
                OUTPUT_DIR / f"embeddings_{model_name}_vlm_output.npz",
                human_embeddings=human_embeddings,
                robot_embeddings=robot_embeddings,
                human_pooled=human_pooled,
                robot_pooled=robot_pooled
            )
            
            # 清理显存
            del policy
            torch.cuda.empty_cache()
            
        except Exception as e:
            logger.error(f"Error processing {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 保存所有度量
    with open(OUTPUT_DIR / "alignment_metrics_vlm_output.json", 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    logger.info("=" * 80)
    logger.info("Analysis Complete!")
    logger.info(f"Results saved to {OUTPUT_DIR}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()