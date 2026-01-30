"""
Analyze vision token embeddings alignment between human and robot data
across different VLA models (SmolVLA, Pi0.5, Pi0-FAST, GR00T, X-VLA)
"""

import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from pathlib import Path
import logging
from typing import Dict, List, Tuple
from tqdm import tqdm

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 配置
# DATA_DIR = Path("/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic")
# HUMAN_DATA_PATH = DATA_DIR / "bowlplace_human.hdf5"
# ROBOT_DATA_PATH = DATA_DIR / "bowlplace_robot.hdf5"
LEROBOT_DATA_ROOT = Path("./lerobot_datasets")
HUMAN_REPO_ID = "duzetao/egomimic-all-human-v3"
ROBOT_REPO_ID = "duzetao/egomimic-all-robot-v3"
HUMAN_ROOT = LEROBOT_DATA_ROOT / "duzetao" / "egomimic-all-human-v3"
ROBOT_ROOT = LEROBOT_DATA_ROOT / "duzetao" / "egomimic-all-robot-v3"
TEST_EPISODES_FILE = Path("./outputs/smolvla_all_balanced/test_episodes.json")

OUTPUT_DIR = Path("./human_robot_alignment_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

# 模型配置
MODELS_TO_TEST = {
    # "smolvla": "/media/duzt/88B8CD0A191F3702/smolvla",
    "smolvla": "/media/duzt/88B8CD0A191F3702/smolvla",
    # "smolvla_trained": "./outputs/smolvla_all_balanced/final",  # 你训练好的模型
    # "pi05": "/media/duzt/88B8CD0A191F3702/pi05_base",  # 需要确认实际的 hub 名称
    # "pi0fast": "lerobot/pi0fast_base",
    # "groot": "nvidia/groot_n1_5",
    # "xvla": "lerobot/xvla_base",
}

# 数据采样配置
NUM_SAMPLES = 500  # 每个数据集采样的样本数
BATCH_SIZE = 8
# NUM_SAMPLES = 100  # 从 500 改为 20，每个数据集只取 20 个样本
# BATCH_SIZE = 2    # 从 8 改为 2，减少显存占用
# MAX_DEMOS = 2     # 只加载前 2 个 demos

class VisionEmbeddingExtractor:
    """提取不同 VLA 模型的 vision embeddings"""
    
    def __init__(self, model_name: str, model_path: str, device: str = "cuda"):
        self.model_name = model_name
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None
        
    def load_model(self):
        """加载模型和处理器"""
        logger.info(f"Loading {self.model_name} from {self.model_path}...")
        
        # if self.model_name == "smolvla":
        #     # from lerobot.policies.smolvla import SmolVLAPolicy
        #     from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        #     self.model = SmolVLAPolicy.from_pretrained(self.model_path)
        #     self.model = self.model.to(self.device)
        #     self.model.eval()
            

        if self.model_name in ["smolvla", "smolvla_trained", "smolvla_pretrained"]:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            
            # 检查路径是本地路径还是 HuggingFace Hub ID
            model_path = Path(self.model_path)
            if model_path.exists():
                # 本地路径
                self.model = SmolVLAPolicy.from_pretrained(str(model_path))
            else:
                # HuggingFace Hub ID
                self.model = SmolVLAPolicy.from_pretrained(self.model_path)
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"{self.model_name} loaded successfully!")
        elif self.model_name == "pi05":
            from lerobot.policies.pi05 import PI05Policy
            self.model = PI05Policy.from_pretrained(self.model_path)
            self.model = self.model.to(self.device)
            self.model.eval()
            
        elif self.model_name == "pi0fast":
            # from lerobot.policies.pi0_fast import Pi0FastPolicy
            from lerobot.policies.pi0_fast import PI0FastPolicy
            self.model = PI0FastPolicy.from_pretrained(self.model_path)
            self.model = self.model.to(self.device)
            self.model.eval()
            
        elif self.model_name == "groot":
            # from lerobot.policies.groot import GR00TPolicy
            # self.model = GR00TPolicy.from_pretrained(self.model_path)
            from lerobot.policies.groot import GrootPolicy
            self.model = GrootPolicy.from_pretrained(self.model_path)
            self.model = self.model.to(self.device)
            self.model.eval()
            
        elif self.model_name == "xvla":
            from lerobot.policies.xvla import XVLAPolicy
            self.model = XVLAPolicy.from_pretrained(self.model_path)
            self.model = self.model.to(self.device)
            self.model.eval()
        
        logger.info(f"{self.model_name} loaded successfully!")
    
    def extract_vision_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """
        提取 VLM 最后一层的 vision token embeddings
        
        Args:
            images: shape (B, C, H, W) or (B, H, W, C)
            
        Returns:
            embeddings: shape (B, num_vision_tokens, hidden_dim)
        """
        with torch.no_grad():
            # if self.model_name in ["smolvla", "pi05", "pi0fast"]:
            if self.model_name in ["smolvla", "smolvla_trained", "smolvla_pretrained", "pi05", "pi0fast"]:
                # 这些模型都基于 PaliGemma/SmolVLM 架构
                # 需要访问内部的 embed_image 方法并获取最后一层输出
                
                # 确保图像格式正确
                if images.ndim == 4 and images.shape[-1] == 3:  # (B, H, W, C)
                    images = images.permute(0, 3, 1, 2)  # -> (B, C, H, W)
                
                images = images.to(self.device)
                
                # 获取 vision embeddings
                # if self.model_name == "smolvla":
                #     # 访问 SmolVLM 的 vision encoder
                #     vlm_model = self.model.model.vlm
                #     vision_outputs = vlm_model.get_vlm_model().vision_model(
                #         pixel_values=images.to(dtype=vlm_model.get_vlm_model().vision_model.dtype)
                #     )
                #     vision_embeds = vision_outputs.last_hidden_state
                #     # 经过 connector
                #     vision_embeds = vlm_model.get_vlm_model().connector(vision_embeds)
                # if self.model_name == "smolvla":
                #     # 访问 SmolVLM 的 vision encoder（通过 vlm_with_expert）
                #     vlm_with_expert = self.model.model.vlm_with_expert
                #     base_vlm = vlm_with_expert.get_vlm_model()

                #     vision_outputs = base_vlm.vision_model(
                #         pixel_values=images.to(dtype=base_vlm.vision_model.dtype)
                #     )
                #     vision_embeds = vision_outputs.last_hidden_state
                #     # 经过 connector
                #     vision_embeds = base_vlm.connector(vision_embeds)

                # if self.model_name == "smolvla":
                #     # 通过 vlm_with_expert 拿到基础 VLM 和 processor
                #     # 方法1: 直接使用 embed_image (最简单)
                #     vlm_with_expert = self.model.model.vlm_with_expert
                    
                #     # SmolVLA 的 embed_image 需要预处理后的图像
                #     # 我们需要 resize 到模型期望的尺寸
                #     from torchvision.transforms import Resize, Normalize
                #     import torch.nn.functional as F
                    
                #     # SmolVLM 通常使用 384x384 的图像
                #     target_size = 384
                #     if images.shape[-2:] != (target_size, target_size):
                #         images = F.interpolate(
                #             images, 
                #             size=(target_size, target_size), 
                #             mode='bilinear', 
                #             align_corners=False
                #         )
                    
                #     # 归一化 (ImageNet stats)
                #     mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
                #     std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
                #     images = (images - mean) / std
                    
                #     # 现在调用 embed_image
                #     vision_embeds = vlm_with_expert.embed_image(images)

                #     vision_embeds = vision_embeds.to(torch.float32)

                # if self.model_name in ["smolvla", "smolvla_trained", "smolvla_pretrained"]:
                #     # 通过 vlm_with_expert 拿到基础 VLM
                #     vlm_with_expert = self.model.model.vlm_with_expert
                    
                #     # 确保图像格式正确
                #     if images.ndim == 4 and images.shape[-1] == 3:  # (B, H, W, C)
                #         images = images.permute(0, 3, 1, 2)  # -> (B, C, H, W)
                    
                #     images = images.to(self.device)
                    
                #     # SmolVLA 的 embed_image 需要预处理后的图像
                #     from torchvision.transforms import Resize, Normalize
                #     import torch.nn.functional as F
                    
                #     # SmolVLM 通常使用 384x384 的图像（但训练时可能用了其他尺寸）
                #     # 检查模型配置
                #     if hasattr(self.model.config, 'resize_imgs_with_padding'):
                #         target_size = self.model.config.resize_imgs_with_padding[0]  # 通常是 512
                #     else:
                #         target_size = 384  # 默认值
                    
                #     if images.shape[-2:] != (target_size, target_size):
                #         images = F.interpolate(
                #             images, 
                #             size=(target_size, target_size), 
                #             mode='bilinear', 
                #             align_corners=False
                #         )
                    
                #     # 归一化 (ImageNet stats)
                #     mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
                #     std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
                #     images = (images - mean) / std
                    
                #     # 现在调用 embed_image
                #     vision_embeds = vlm_with_expert.embed_image(images)
                #     vision_embeds = vision_embeds.to(torch.float32)
                    
                #     return vision_embeds

                if self.model_name in ["smolvla", "smolvla_trained", "smolvla_pretrained"]:
                    vlm_with_expert = self.model.model.vlm_with_expert
                    # ===== 图像预处理（必须！）=====
                    # 1. 确保格式是 (B, C, H, W)
                    if images.ndim == 4 and images.shape[-1] == 3:  # (B, H, W, C)
                        images = images.permute(0, 3, 1, 2)  # -> (B, C, H, W)
                    
                    images = images.to(self.device)
                    
                    # 2. Resize 到模型期望的尺寸
                    import torch.nn.functional as F
                    
                    # 检查模型配置获取目标尺寸
                    if hasattr(self.model.config, 'resize_imgs_with_padding'):
                        target_size = self.model.config.resize_imgs_with_padding[0]  # 通常是 512
                    else:
                        target_size = 384  # 默认值
                    
                    # 确保图像是 float32 且在 [0, 1] 范围
                    if images.dtype != torch.float32:
                        images = images.float()
                    if images.max() > 1.0:
                        images = images / 255.0
                    
                    # Resize
                    if images.shape[-2:] != (target_size, target_size):
                        images = F.interpolate(
                            images, 
                            size=(target_size, target_size), 
                            mode='bilinear', 
                            align_corners=False
                        )
                    
                    # 3. 归一化 (ImageNet stats)
                    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
                    images = (images - mean) / std
                    # ===== 图像预处理结束 =====
                    
                    # 准备完整输入
                    batch_size = images.shape[0]
                    
                    # Language tokens
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
                    text = ["observe"] * batch_size
                    text_inputs = tokenizer(text, return_tensors="pt", padding=True).to(self.device)
                    lang_tokens = text_inputs.input_ids
                    lang_masks = text_inputs.attention_mask.bool()
                    
                    # State - 需要 pad 到 max_state_dim (32)
                    state_raw = torch.zeros(batch_size, 6, dtype=torch.float32, device=self.device)
                    
                    # 方法1：使用 pad_vector（推荐）
                    from lerobot.policies.smolvla.modeling_smolvla import pad_vector
                    state = pad_vector(state_raw, self.model.config.max_state_dim)
                    img_masks = [torch.ones(batch_size, dtype=torch.bool, device=self.device)]
                    
                    # Embed prefix（构建 vision + language + state 序列）
                    prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.model.embed_prefix(
                        images=[images],
                        img_masks=img_masks,
                        lang_tokens=lang_tokens,
                        lang_masks=lang_masks,
                        state=state,
                    )
                    
                    # # 创建最小的 suffix（只需要触发 forward）
                    # dummy_actions = torch.zeros(batch_size, 1, 32, device=self.device)
                    # dummy_time = torch.zeros(batch_size, device=self.device)
                    # suffix_embs, suffix_pad_masks, suffix_att_masks = self.model.model.embed_suffix(
                    #     dummy_actions, dummy_time
                    # )
                    
                    # Forward 通过 VLM
                    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
                    
                    # pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
                    # att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
                    # att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
                    # position_ids = torch.cumsum(pad_masks, dim=1) - 1
                    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
                    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

                    # 关键：这里返回 (prefix_out, suffix_out)
                    # (prefix_out, suffix_out), _ = vlm_with_expert.forward(
                    #     attention_mask=att_2d_masks,
                    #     position_ids=position_ids,
                    #     past_key_values=None,
                    #     inputs_embeds=[prefix_embs, suffix_embs],
                    #     use_cache=False,
                    #     fill_kv_cache=False,
                    # )
                    outputs_embeds, _ = vlm_with_expert.forward(
                        attention_mask=prefix_att_2d_masks,  # 只有 prefix 的 attention mask
                        position_ids=prefix_position_ids,
                        past_key_values=None,
                        inputs_embeds=[prefix_embs, None],  # ← suffix 是 None！
                        use_cache=False,
                        fill_kv_cache=True,
                    )
                    prefix_out = outputs_embeds[0]  # ← 取第一个元素！
                    
                    # 从 prefix_out 中提取 vision tokens
                    # prefix_out 的结构：[image_start, vision_tokens, image_end, language_tokens, state_tokens]
                    
                    # 先获取原始 vision embeddings 的数量
                    vision_emb_raw = vlm_with_expert.embed_image(images)
                    num_vision_patches = vision_emb_raw.shape[1]  # 例如 256
                    
                    # 计算偏移（如果有特殊 tokens）
                    offset = 1 if self.model.config.add_image_special_tokens else 0
                    
                    # 提取经过 VLM 处理后的 vision tokens
                    vision_embeds = prefix_out[:, offset:offset+num_vision_patches, :]
                    vision_embeds = vision_embeds.to(torch.float32)
                    
                    return vision_embeds  # 这是经过 VLM Transformer 处理后的！
                elif self.model_name in ["pi05", "pi0fast"]:
                    # # Pi0.5 使用 PaliGemma
                    # paligemma = self.model.model.paligemma_with_expert.paligemma

                    # # 在调用 vision_tower 前，按 PI05 预处理：
                    # # 1) 确保是 (B, C, H, W)
                    # # 2) resize+pad 到 224x224（或 model.config.image_resolution）
                    # # 3) [0,1] -> [-1,1]
                    # from lerobot.policies.pi05.modeling_pi05 import resize_with_pad_torch

                    # target_h, target_w = self.model.config.image_resolution  # 默认 (224, 224)

                    # if images.ndim == 4 and images.shape[-1] == 3:  # (B, H, W, C)
                    #     images = images.permute(0, 3, 1, 2)  # -> (B, C, H, W)

                    # # resize_with_pad_torch 期望 channels-last，所以先转 HWC
                    # img_hwc = images.permute(0, 2, 3, 1)  # (B, H, W, C)
                    # if img_hwc.shape[1:3] != (target_h, target_w):
                    #     img_hwc = resize_with_pad_torch(img_hwc, target_h, target_w)
                    # images = img_hwc.permute(0, 3, 1, 2)  # back to (B, C, H, W)

                    # images = images * 2.0 - 1.0  # [0,1] -> [-1,1]

                    # # 通过 vision tower
                    # vision_outputs = paligemma.vision_tower(
                    #     pixel_values=images.to(dtype=paligemma.vision_tower.dtype)
                    # )
                    # vision_embeds = vision_outputs.last_hidden_state
                    # # 经过 multi-modal projector
                    # vision_embeds = paligemma.multi_modal_projector(vision_embeds)
                    # 1. 准备输入
                    # Image masks (all valid)
                    img_masks = [torch.ones(BATCH_SIZE, dtype=torch.bool, device=self.device)]
                    
                    # Simple language prompt
                    text = ["observe"] * BATCH_SIZE
                    
                    # 通过 model 的 processor/tokenizer 处理
                    # Pi0.5 使用 PaliGemma processor
                    from transformers import AutoTokenizer
                    import torch.nn.functional as F  # 放到文件最上面的 imports 区域
                    tokenizer = AutoTokenizer.from_pretrained("/media/duzt/88B8CD0A191F3702/paligemma-3b-pt-224")
                    
                    text_inputs = tokenizer(
                        text,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=True
                    ).to(self.device)
                    
                    tokens = text_inputs.input_ids
                    masks = text_inputs.attention_mask.bool()
                    
                    # Resize images
                    target_size = 224
                    if images.shape[-2:] != (target_size, target_size):
                        images = F.interpolate(
                            images, 
                            size=(target_size, target_size), 
                            mode='bilinear', 
                            align_corners=False
                        )
                    
                    # Normalize (PaliGemma uses [-1, 1])
                    mean = torch.tensor([0.5, 0.5, 0.5], device=images.device).view(1, 3, 1, 1)
                    std = torch.tensor([0.5, 0.5, 0.5], device=images.device).view(1, 3, 1, 1)
                    images = (images - mean) / std
                    
                    # 2. Embed prefix (vision + language)
                    prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.model.embed_prefix(
                        images=[images],
                        img_masks=img_masks,
                        tokens=tokens,
                        masks=masks
                    )
                    
                    # 3. 准备 attention masks
                    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
                    att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
                    position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
                    att_2d_masks_4d = self.model.model._prepare_attention_masks_4d(att_2d_masks)
                    
                    # 4. Forward through VLA
                    paligemma_with_expert = self.model.model.paligemma_with_expert
                    (prefix_out, _), _ = paligemma_with_expert.forward(
                        attention_mask=att_2d_masks_4d,
                        position_ids=position_ids,
                        past_key_values=None,
                        inputs_embeds=[prefix_embs, None],
                        use_cache=False,
                        adarms_cond=[None, None],
                    )
                    
                    # 5. 提取 vision tokens 部分
                    # PaliGemma 的 vision tokens 是前 256 个
                    num_vision_tokens = 256  # PaliGemma 的 vision token 数量
                    vision_embeds = prefix_out[:, :num_vision_tokens, :]




                return vision_embeds
                
            elif self.model_name == "groot":
                # GR00T 使用 Eagle2 vision encoder
                images = images.to(self.device)
                eagle_model = self.model.model.eagle_model
                vision_embeds = eagle_model.extract_feature(images)
                return vision_embeds
                
            elif self.model_name == "xvla":
                # X-VLA 使用 Florence-2 encoder
                images = images.to(self.device)
                florence_model = self.model.model.vlm
                vision_embeds = florence_model._encode_image(images)
                return vision_embeds
        
        return None


# def load_hdf5_samples(
#     hdf5_path: Path,
#     camera_name: str = "front_img_1",
#     num_samples: int = 500,
#     demo_names: List[str] = None
# ) -> np.ndarray:
#     """
#     从 HDF5 文件中加载图像样本
    
#     Args:
#         hdf5_path: HDF5 文件路径
#         camera_name: 相机名称
#         num_samples: 采样数量
#         demo_names: demo 名称列表，如果为 None 则自动检测
        
#     Returns:
#         images: shape (num_samples, H, W, C)
#     """
#     logger.info(f"Loading samples from {hdf5_path}...")
    
#     with h5py.File(hdf5_path, 'r') as f:
#         if demo_names is None:
#             # 自动检测所有 demo
#             demo_names = [k for k in f.keys() if k.startswith('demo_')]
        
#         all_images = []
#         for demo_name in demo_names:
#             if demo_name not in f:
#                 logger.warning(f"Demo {demo_name} not found in {hdf5_path}")
#                 continue
                
#             demo_group = f[demo_name]
#             obs_group = demo_group['obs']
            
#             if camera_name in obs_group:
#                 images = obs_group[camera_name][:]
#                 all_images.append(images)
#             else:
#                 logger.warning(f"Camera {camera_name} not found in {demo_name}")
        
#         if not all_images:
#             raise ValueError(f"No images found in {hdf5_path}")
        
#         # 合并所有 demo 的图像
#         all_images = np.concatenate(all_images, axis=0)
        
#         # 随机采样
#         if len(all_images) > num_samples:
#             indices = np.random.choice(len(all_images), num_samples, replace=False)
#             all_images = all_images[indices]
        
#         logger.info(f"Loaded {len(all_images)} images with shape {all_images.shape}")
#         return all_images
# def load_hdf5_samples(
#     hdf5_path: Path,
#     camera_name: str = "front_img_1",
#     num_samples: int = 500,
#     demo_names: List[str] = None
# ) -> np.ndarray:
#     """
#     从 HDF5 文件中加载图像样本
    
#     Args:
#         hdf5_path: HDF5 文件路径
#         camera_name: 相机名称
#         num_samples: 采样数量
#         demo_names: demo 名称列表，如果为 None 则自动检测
        
#     Returns:
#         images: shape (num_samples, H, W, C)
#     """
#     logger.info(f"Loading samples from {hdf5_path}...")
    
#     with h5py.File(hdf5_path, 'r') as f:
#         # 数据在 'data' 组下
#         if 'data' not in f:
#             raise ValueError(f"'data' group not found in {hdf5_path}")
        
#         data_group = f['data']
        
#         if demo_names is None:
#             # 自动检测所有 demo
#             demo_names = [k for k in data_group.keys() if k.startswith('demo_')]
        
#         logger.info(f"Found {len(demo_names)} demos: {demo_names[:5]}..." if len(demo_names) > 5 else f"Found demos: {demo_names}")
        
#         all_images = []
#         for demo_name in demo_names:
#             if demo_name not in data_group:
#                 logger.warning(f"Demo {demo_name} not found in data group")
#                 continue
                
#             demo_group = data_group[demo_name]
            
#             # 检查是否有 obs 组
#             if 'obs' not in demo_group:
#                 logger.warning(f"'obs' group not found in {demo_name}")
#                 continue
                
#             obs_group = demo_group['obs']
            
#             if camera_name in obs_group:
#                 images = obs_group[camera_name][:]
#                 all_images.append(images)
#                 logger.info(f"  Loaded {len(images)} images from {demo_name}/{camera_name}")
#             else:
#                 available_cameras = list(obs_group.keys())
#                 logger.warning(f"Camera {camera_name} not found in {demo_name}. Available: {available_cameras}")
        
#         if not all_images:
#             raise ValueError(f"No images found in {hdf5_path} with camera {camera_name}")
        
#         # 合并所有 demo 的图像
#         all_images = np.concatenate(all_images, axis=0)
        
#         # 随机采样
#         if len(all_images) > num_samples:
#             indices = np.random.choice(len(all_images), num_samples, replace=False)
#             all_images = all_images[indices]
        
#         logger.info(f"Final dataset: {len(all_images)} images with shape {all_images.shape}")
#         return all_images
# 在 load_hdf5_samples 函数之前添加新函数

def load_lerobot_test_samples(
    repo_id: str,
    root: Path,
    test_episodes: list[int],
    camera_name: str = "front_img_1",
    num_samples: int = 500,
) -> np.ndarray:
    """
    从 LeRobot 数据集加载测试集图像样本
    
    Args:
        repo_id: 数据集 repo_id
        root: 数据集根目录
        test_episodes: 测试集 episode 索引列表
        camera_name: 相机名称
        num_samples: 采样数量
        
    Returns:
        images: shape (num_samples, H, W, C), uint8 格式
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    
    logger.info(f"Loading test samples from {repo_id} (episodes: {test_episodes[:5]}...)")
    
    # 创建数据集（只加载测试集episodes）
    dataset = LeRobotDataset(
        repo_id,
        root=str(root),
        episodes=test_episodes,
    )
    
    logger.info(f"Dataset loaded: {len(dataset)} frames from {len(test_episodes)} episodes")
    
    # 收集所有图像
    all_images = []
    image_key = f"observation.images.{camera_name}"
    
    # 随机采样帧
    if len(dataset) > num_samples:
        indices = np.random.choice(len(dataset), num_samples, replace=False)
    else:
        indices = np.arange(len(dataset))
    
    logger.info(f"Sampling {len(indices)} frames...")
    
    for idx in tqdm(indices, desc="Loading images"):
        sample = dataset[idx]
        
        if image_key in sample:
            img = sample[image_key]
            
            # 转换为 numpy array
            if isinstance(img, torch.Tensor):
                img = img.cpu().numpy()
            
            # 确保是 (H, W, C) 格式，uint8
            if img.ndim == 3:
                if img.shape[0] == 3:  # (C, H, W)
                    img = img.transpose(1, 2, 0)
                # 归一化到 [0, 255]
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
            
            all_images.append(img)
        else:
            logger.warning(f"Image key {image_key} not found in sample {idx}")
    
    if not all_images:
        raise ValueError(f"No images found with key {image_key}")
    
    all_images = np.array(all_images)
    logger.info(f"Loaded {len(all_images)} images with shape {all_images.shape}")
    
    return all_images


def load_hdf5_samples(
    hdf5_path: Path,
    camera_name: str = "front_img_1",
    num_samples: int = 500,
    demo_names: List[str] = None,
    max_demos: int = 2  # 添加这个参数
) -> np.ndarray:
    """
    从 HDF5 文件中加载图像样本
    
    Args:
        hdf5_path: HDF5 文件路径
        camera_name: 相机名称
        num_samples: 采样数量
        demo_names: demo 名称列表，如果为 None 则自动检测
        max_demos: 最多加载的 demo 数量
        
    Returns:
        images: shape (num_samples, H, W, C)
    """
    logger.info(f"Loading samples from {hdf5_path}...")
    
    with h5py.File(hdf5_path, 'r') as f:
        # 数据在 'data' 组下
        if 'data' not in f:
            raise ValueError(f"'data' group not found in {hdf5_path}")
        
        data_group = f['data']
        
        if demo_names is None:
            # 自动检测所有 demo
            all_demos = [k for k in data_group.keys() if k.startswith('demo_')]
            # 只取前 max_demos 个
            demo_names = sorted(all_demos)[:max_demos]  # 添加这行限制
        
        logger.info(f"Found {len(demo_names)} demos to load: {demo_names}")
        
        all_images = []
        for demo_name in demo_names:
            if demo_name not in data_group:
                logger.warning(f"Demo {demo_name} not found in data group")
                continue
                
            demo_group = data_group[demo_name]
            
            # 检查是否有 obs 组
            if 'obs' not in demo_group:
                logger.warning(f"'obs' group not found in {demo_name}")
                continue
                
            obs_group = demo_group['obs']
            
            if camera_name in obs_group:
                # 只加载一部分数据，不要全部加载
                total_frames = obs_group[camera_name].shape[0]
                # 每个 demo 只取一些样本
                samples_per_demo = min(100, total_frames)  # 每个 demo 最多 100 帧
                indices = np.linspace(0, total_frames-1, samples_per_demo, dtype=int)
                images = obs_group[camera_name][indices]
                
                all_images.append(images)
                logger.info(f"  Loaded {len(images)} images from {demo_name}/{camera_name} (total: {total_frames})")
            else:
                available_cameras = list(obs_group.keys())
                logger.warning(f"Camera {camera_name} not found in {demo_name}. Available: {available_cameras}")
        
        if not all_images:
            raise ValueError(f"No images found in {hdf5_path} with camera {camera_name}")
        
        # 合并所有 demo 的图像
        all_images = np.concatenate(all_images, axis=0)
        logger.info(f"Total images before sampling: {len(all_images)}")
        
        # 随机采样
        if len(all_images) > num_samples:
            indices = np.random.choice(len(all_images), num_samples, replace=False)
            all_images = all_images[indices]
        
        logger.info(f"Final dataset: {len(all_images)} images with shape {all_images.shape}")
        return all_images

def extract_embeddings_batch(
    extractor: VisionEmbeddingExtractor,
    images: np.ndarray,
    batch_size: int = 8
) -> np.ndarray:
    """
    批量提取 embeddings
    
    Args:
        extractor: embedding 提取器
        images: shape (N, H, W, C), uint8 格式
        batch_size: 批大小
        
    Returns:
        embeddings: shape (N, num_tokens, hidden_dim)
    """
    all_embeddings = []
    
    for i in tqdm(range(0, len(images), batch_size), desc=f"Extracting {extractor.model_name}"):
        batch_images = images[i:i+batch_size]
        
        # 转换为 tensor 并归一化
        batch_tensor = torch.from_numpy(batch_images).float() / 255.0
        
        # 提取 embeddings
        batch_embeddings = extractor.extract_vision_embeddings(batch_tensor)
        
        # 转换为 numpy
        all_embeddings.append(batch_embeddings.cpu().numpy())
    
    all_embeddings = np.concatenate(all_embeddings, axis=0)
    logger.info(f"Extracted embeddings shape: {all_embeddings.shape}")
    
    return all_embeddings


def compute_mean_pooled_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    对 vision tokens 进行 mean pooling
    
    Args:
        embeddings: shape (N, num_tokens, hidden_dim)
        
    Returns:
        pooled: shape (N, hidden_dim)
    """
    return embeddings.mean(axis=1)


def visualize_tsne(
    human_embeddings: np.ndarray,
    robot_embeddings: np.ndarray,
    model_name: str,
    output_path: Path,
    perplexity: int = 5,
    n_iter: int = 1000
):
    """
    使用 t-SNE 可视化 human 和 robot embeddings 的对齐情况
    
    Args:
        human_embeddings: shape (N, hidden_dim)
        robot_embeddings: shape (M, hidden_dim)
        model_name: 模型名称
        output_path: 输出路径
        perplexity: t-SNE perplexity 参数
        n_iter: t-SNE 迭代次数
    """
    logger.info(f"Running t-SNE for {model_name}...")
    
    # 合并 embeddings
    all_embeddings = np.concatenate([human_embeddings, robot_embeddings], axis=0)
    labels = np.array(['Human'] * len(human_embeddings) + ['Robot'] * len(robot_embeddings))
    
    # 运行 t-SNE
    # tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
    # embeddings_2d = tsne.fit_transform(all_embeddings)
    # 运行 t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter, random_state=42)
    embeddings_2d = tsne.fit_transform(all_embeddings)
    
    # 可视化
    plt.figure(figsize=(12, 10))
    
    # 分别绘制 human 和 robot
    human_mask = labels == 'Human'
    robot_mask = labels == 'Robot'
    
    plt.scatter(
        embeddings_2d[human_mask, 0],
        embeddings_2d[human_mask, 1],
        c='blue',
        label='Human',
        alpha=0.6,
        s=50
    )
    plt.scatter(
        embeddings_2d[robot_mask, 0],
        embeddings_2d[robot_mask, 1],
        c='red',
        label='Robot',
        alpha=0.6,
        s=50
    )
    
    plt.title(f't-SNE Visualization of Vision Embeddings\n{model_name}', fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 保存图像
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved t-SNE plot to {output_path}")
    plt.close()


# def compute_alignment_metrics(
#     human_embeddings: np.ndarray,
#     robot_embeddings: np.ndarray
# ) -> Dict[str, float]:
#     """
#     计算 human 和 robot embeddings 的对齐度量
    
#     Returns:
#         metrics: 包含各种度量的字典
#     """
#     from scipy.spatial.distance import cdist
    
#     # 1. 平均最近邻距离
#     distances = cdist(human_embeddings, robot_embeddings, metric='cosine')
#     human_to_robot_min_dist = distances.min(axis=1).mean()
#     robot_to_human_min_dist = distances.min(axis=0).mean()
    
#     # 2. 中心距离
#     human_center = human_embeddings.mean(axis=0)
#     robot_center = robot_embeddings.mean(axis=0)
#     center_distance = np.linalg.norm(human_center - robot_center)
    
#     # 3. 余弦相似度（中心向量）
#     human_center_norm = human_center / np.linalg.norm(human_center)
#     robot_center_norm = robot_center / np.linalg.norm(robot_center)
#     center_cosine_sim = np.dot(human_center_norm, robot_center_norm)
    
#     return {
#         "human_to_robot_avg_dist": float(human_to_robot_min_dist),
#         "robot_to_human_avg_dist": float(robot_to_human_min_dist),
#         "center_l2_distance": float(center_distance),
#         "center_cosine_similarity": float(center_cosine_sim)
#     }

def compute_alignment_metrics(
    human_embeddings: np.ndarray,
    robot_embeddings: np.ndarray
) -> Dict[str, float]:
    """
    计算 human 和 robot embeddings 的对齐度量
    """
    from scipy.spatial.distance import cdist
    from scipy.stats import wasserstein_distance
    
    # 1. 平均最近邻距离
    distances = cdist(human_embeddings, robot_embeddings, metric='cosine')
    human_to_robot_min_dist = distances.min(axis=1).mean()
    robot_to_human_min_dist = distances.min(axis=0).mean()
    
    # 2. 中心距离
    human_center = human_embeddings.mean(axis=0)
    robot_center = robot_embeddings.mean(axis=0)
    center_distance = np.linalg.norm(human_center - robot_center)
    
    # 3. 余弦相似度（中心向量）
    human_center_norm = human_center / np.linalg.norm(human_center)
    robot_center_norm = robot_center / np.linalg.norm(robot_center)
    center_cosine_sim = np.dot(human_center_norm, robot_center_norm)
    
    # 4. 新增：分布重叠度量
    # 计算每个维度的 overlap
    overlaps = []
    for dim in range(human_embeddings.shape[1]):
        h_vals = human_embeddings[:, dim]
        r_vals = robot_embeddings[:, dim]
        
        # 计算重叠区间
        h_min, h_max = h_vals.min(), h_vals.max()
        r_min, r_max = r_vals.min(), r_vals.max()
        overlap_start = max(h_min, r_min)
        overlap_end = min(h_max, r_max)
        
        if overlap_end > overlap_start:
            overlap_ratio = (overlap_end - overlap_start) / (max(h_max, r_max) - min(h_min, r_min))
            overlaps.append(overlap_ratio)
        else:
            overlaps.append(0.0)
    
    avg_overlap = np.mean(overlaps)
    
    # 5. 新增：平均成对距离
    pairwise_dist = cdist(human_embeddings, robot_embeddings, metric='cosine').mean()
    
    # 6. 新增：方差比较
    human_var = np.var(human_embeddings, axis=0).mean()
    robot_var = np.var(robot_embeddings, axis=0).mean()
    var_ratio = min(human_var, robot_var) / max(human_var, robot_var)
    
    return {
        "human_to_robot_avg_dist": float(human_to_robot_min_dist),
        "robot_to_human_avg_dist": float(robot_to_human_min_dist),
        "center_l2_distance": float(center_distance),
        "center_cosine_similarity": float(center_cosine_sim),
        "average_overlap_ratio": float(avg_overlap),  # 新增
        "pairwise_cosine_distance": float(pairwise_dist),  # 新增
        "variance_ratio": float(var_ratio),  # 新增
    }

# def main():
#     """主函数"""
    
#     # 设置随机种子
#     np.random.seed(42)
#     torch.manual_seed(42)
    
#     # 加载数据
#     logger.info("=" * 80)
#     logger.info("Loading Human and Robot Data")
#     logger.info("=" * 80)
    
#     # 使用前几个 demo（不要指定具体名称，让函数自动检测）
#     human_images = load_hdf5_samples(
#         HUMAN_DATA_PATH,
#         camera_name="front_img_1",
#         num_samples=NUM_SAMPLES,  # 只取 20 个样本
#         max_demos=2  # 只加载前 2 个 demos
#     )
    
#     robot_images = load_hdf5_samples(
#         ROBOT_DATA_PATH,
#         camera_name="front_img_1",
#         num_samples=NUM_SAMPLES,  # 只取 20 个样本
#         max_demos=2  # 只加载前 2 个 demos
#     )
    
#     # 保存一些示例图像
#     fig, axes = plt.subplots(2, 4, figsize=(16, 8))
#     for i in range(4):
#         axes[0, i].imshow(human_images[i])
#         axes[0, i].set_title(f"Human {i}")
#         axes[0, i].axis('off')
        
#         axes[1, i].imshow(robot_images[i])
#         axes[1, i].set_title(f"Robot {i}")
#         axes[1, i].axis('off')
    
#     plt.tight_layout()
#     plt.savefig(OUTPUT_DIR / "sample_images.png", dpi=150)
#     plt.close()
    
#     # 对每个模型进行分析
#     all_metrics = {}
    
#     for model_name, model_path in MODELS_TO_TEST.items():
#         logger.info("=" * 80)
#         logger.info(f"Analyzing {model_name}")
#         logger.info("=" * 80)
        
#         try:
#             # 创建提取器并加载模型
#             extractor = VisionEmbeddingExtractor(model_name, model_path)
#             extractor.load_model()
            
#             # 提取 embeddings
#             human_embeddings = extract_embeddings_batch(
#                 extractor, human_images, batch_size=BATCH_SIZE
#             )
#             robot_embeddings = extract_embeddings_batch(
#                 extractor, robot_images, batch_size=BATCH_SIZE
#             )
            
#             # Mean pooling
#             human_pooled = compute_mean_pooled_embeddings(human_embeddings)
#             robot_pooled = compute_mean_pooled_embeddings(robot_embeddings)
            
#             # 计算对齐度量
#             metrics = compute_alignment_metrics(human_pooled, robot_pooled)
#             all_metrics[model_name] = metrics
            
#             logger.info(f"Alignment metrics for {model_name}:")
#             for key, value in metrics.items():
#                 logger.info(f"  {key}: {value:.4f}")
            
#             # t-SNE 可视化
#             visualize_tsne(
#                 human_pooled,
#                 robot_pooled,
#                 model_name=model_name.upper(),
#                 output_path=OUTPUT_DIR / f"tsne_{model_name}.png"
#             )
            
#             # 保存 embeddings
#             np.savez(
#                 OUTPUT_DIR / f"embeddings_{model_name}.npz",
#                 human_embeddings=human_embeddings,
#                 robot_embeddings=robot_embeddings,
#                 human_pooled=human_pooled,
#                 robot_pooled=robot_pooled
#             )
            
#         except Exception as e:
#             logger.error(f"Error processing {model_name}: {e}")
#             import traceback
#             traceback.print_exc()
#             continue
    
#     # 保存所有度量到文件
#     import json
#     with open(OUTPUT_DIR / "alignment_metrics.json", 'w') as f:
#         json.dump(all_metrics, f, indent=2)
    
#     # 创建对比图
#     if len(all_metrics) > 0:
#         fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
#         models = list(all_metrics.keys())
#         metric_names = [
#             "human_to_robot_avg_dist",
#             "robot_to_human_avg_dist",
#             "center_l2_distance",
#             "center_cosine_similarity"
#         ]
#         metric_titles = [
#             "Human→Robot Avg Distance",
#             "Robot→Human Avg Distance",
#             "Center L2 Distance",
#             "Center Cosine Similarity"
#         ]
        
#         for idx, (metric_name, title) in enumerate(zip(metric_names, metric_titles)):
#             ax = axes[idx // 2, idx % 2]
#             values = [all_metrics[m][metric_name] for m in models]
#             ax.bar(models, values, color='steelblue', alpha=0.7)
#             ax.set_title(title, fontsize=12)
#             ax.set_ylabel('Value', fontsize=10)
#             ax.tick_params(axis='x', rotation=45)
#             ax.grid(True, alpha=0.3)
        
#         plt.tight_layout()
#         plt.savefig(OUTPUT_DIR / "metrics_comparison.png", dpi=300)
#         plt.close()
    
#     logger.info("=" * 80)
#     logger.info("Analysis Complete!")
#     logger.info(f"Results saved to {OUTPUT_DIR}")
#     logger.info("=" * 80)


def main():
    """主函数"""
    
    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 加载测试集episodes
    import json
    with open(TEST_EPISODES_FILE) as f:
        test_episodes_info = json.load(f)
    
    human_test_episodes = test_episodes_info["human_test_episodes"]
    robot_test_episodes = test_episodes_info["robot_test_episodes"]
    
    logger.info(f"Human test episodes: {len(human_test_episodes)}")
    logger.info(f"Robot test episodes: {len(robot_test_episodes)}")
    
    # 加载数据
    logger.info("=" * 80)
    logger.info("Loading Human and Robot Test Data from LeRobot Dataset")
    logger.info("=" * 80)
    
    # 从 LeRobot 数据集加载测试集
    human_images = load_lerobot_test_samples(
        HUMAN_REPO_ID,
        HUMAN_ROOT,
        human_test_episodes,
        camera_name="front_img_1",
        num_samples=NUM_SAMPLES,
    )
    
    robot_images = load_lerobot_test_samples(
        ROBOT_REPO_ID,
        ROBOT_ROOT,
        robot_test_episodes,
        camera_name="front_img_1",
        num_samples=NUM_SAMPLES,
    )
    
    # 保存一些示例图像
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for i in range(min(4, len(human_images))):
        axes[0, i].imshow(human_images[i])
        axes[0, i].set_title(f"Human Test {i}")
        axes[0, i].axis('off')
    
    for i in range(min(4, len(robot_images))):
        axes[1, i].imshow(robot_images[i])
        axes[1, i].set_title(f"Robot Test {i}")
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sample_test_images.png", dpi=150)
    plt.close()
    
    # 对每个模型进行分析
    all_metrics = {}
    
    for model_name, model_path in MODELS_TO_TEST.items():
        logger.info("=" * 80)
        logger.info(f"Analyzing {model_name}")
        logger.info("=" * 80)
        
        try:
            # 创建提取器并加载模型
            extractor = VisionEmbeddingExtractor(model_name, model_path)
            extractor.load_model()
            
            # 提取 embeddings
            human_embeddings = extract_embeddings_batch(
                extractor, human_images, batch_size=BATCH_SIZE
            )
            robot_embeddings = extract_embeddings_batch(
                extractor, robot_images, batch_size=BATCH_SIZE
            )
            
            # Mean pooling
            human_pooled = compute_mean_pooled_embeddings(human_embeddings)
            robot_pooled = compute_mean_pooled_embeddings(robot_embeddings)
            
            # 计算对齐度量
            metrics = compute_alignment_metrics(human_pooled, robot_pooled)
            all_metrics[model_name] = metrics
            
            logger.info(f"Alignment metrics for {model_name}:")
            for key, value in metrics.items():
                logger.info(f"  {key}: {value:.4f}")
            
            # t-SNE 可视化
            visualize_tsne(
                human_pooled,
                robot_pooled,
                model_name=f"{model_name.upper()} (Test Set)",
                output_path=OUTPUT_DIR / f"tsne_{model_name}_test.png"
            )
            
            # 保存 embeddings
            np.savez(
                OUTPUT_DIR / f"embeddings_{model_name}_test.npz",
                human_embeddings=human_embeddings,
                robot_embeddings=robot_embeddings,
                human_pooled=human_pooled,
                robot_pooled=robot_pooled
            )
            
        except Exception as e:
            logger.error(f"Error processing {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 保存所有度量到文件
    import json
    with open(OUTPUT_DIR / "alignment_metrics_test.json", 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    # 创建对比图
    if len(all_metrics) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        models = list(all_metrics.keys())
        metric_names = [
            "human_to_robot_avg_dist",
            "robot_to_human_avg_dist",
            "center_l2_distance",
            "center_cosine_similarity"
        ]
        metric_titles = [
            "Human→Robot Avg Distance",
            "Robot→Human Avg Distance",
            "Center L2 Distance",
            "Center Cosine Similarity"
        ]
        
        for idx, (metric_name, title) in enumerate(zip(metric_names, metric_titles)):
            ax = axes[idx // 2, idx % 2]
            values = [all_metrics[m][metric_name] for m in models]
            ax.bar(models, values, color='steelblue', alpha=0.7)
            ax.set_title(title, fontsize=12)
            ax.set_ylabel('Value', fontsize=10)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "metrics_comparison_test.png", dpi=300)
        plt.close()
    
    logger.info("=" * 80)
    logger.info("Analysis Complete!")
    logger.info(f"Results saved to {OUTPUT_DIR}")
    logger.info("=" * 80)

if __name__ == "__main__":
    main()