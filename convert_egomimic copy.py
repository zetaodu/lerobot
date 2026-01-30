import h5py
import numpy as np
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image
import torch

def convert_egomimic_to_lerobot(
    hdf5_path: str,
    repo_id: str,
    task_name: str,
    fps: int = 30,
    robot_type: str = "unknown",
    push_to_hub: bool = False,
    local_dir: str = None
):
    """
    将EgoMimic HDF5格式转换为LeRobot v3.0格式
    
    Args:
        hdf5_path: HDF5文件路径
        repo_id: Hugging Face repo ID (e.g., "your_username/dataset_name")
        task_name: 任务描述 (e.g., "Place bowl")
        fps: 视频帧率
        robot_type: 机器人类型
        push_to_hub: 是否上传到Hub
        local_dir: 本地保存目录
    """
    
    print(f"开始转换: {hdf5_path}")
    print(f"目标repo: {repo_id}")
    
    with h5py.File(hdf5_path, 'r') as f:
        # 获取所有demo
        demo_keys = sorted([k for k in f['data'].keys() if k.startswith('demo_')])
        print(f"找到 {len(demo_keys)} 个demos")
        
        # 分析第一个demo来确定特征维度
        demo_0 = f['data/demo_0']
        
        # 获取所有图像键
        img_keys = [k for k in demo_0['obs'].keys() if "img" in k and not ("line" in k or "masked" in k or "mask" in k)]
        print(f"检测到摄像头: {img_keys}")
        
        # 获取动作维度
        action_keys = [k for k in demo_0.keys() if 'action' in k]
        print(f"检测到动作键: {action_keys}")
        
        # 选择主要的动作（优先选择不带_act后缀的）
        primary_action_key = None
        for key in ['actions_joints', 'actions_xyz']:
            if key in action_keys:
                primary_action_key = key
                break
        if primary_action_key is None:
            primary_action_key = action_keys[0]
        # if primary_action_key == 'actions_joints_act':
        primary_action_key = 'actions_xyz_act'###########这里确定吧
        
        action_shape = demo_0[primary_action_key].shape
        print(f"使用动作: {primary_action_key}, 形状: {action_shape}")
        
        # 获取第一帧图像来确定分辨率
        first_img = demo_0[f'obs/{img_keys[0]}']
        img_shape = first_img.shape[1:]  # (H, W, C)
        print(f"图像形状: {img_shape}")
        
        # 创建LeRobot数据集
        # 构建相机配置
        cameras = {}
        for cam_key in img_keys:
            cameras[cam_key] = {
                "width": img_shape[1],
                "height": img_shape[0],
                "fps": fps
            }

        sample_action = demo_0[primary_action_key][0]
        if len(sample_action.shape) > 1:
            sample_action = sample_action[0]
        sample_action = np.asarray(sample_action, dtype=np.float32)

        H, W, C = img_shape  # img_shape 是 (H, W, C)
        # 构建 features（注意：你 add_frame 里实际写入的 key 是 observation.images.<cam_key> 和 action）
        # features = {
        #     "action": {"dtype": "float32", "shape": sample_action.shape, "names": None},
        # }
        # features = {
        #     "action": {"dtype": "float32", "shape": (3,), "names": None},
        #     "action_sequence": {"dtype": "float32", "shape": (10, 3), "names": None},
        # }
        features = {
            "action": {"dtype": "float32", "shape": (6,), "names": None},
            "action_sequence": {"dtype": "float32", "shape": (100, 6), "names": None},
        }
        # #机器人动作维度
        # if len(action_shape) == 3:
        #     seq_len, action_dim = action_shape[1], action_shape[2]
        # elif len(action_shape) == 2:
        #     seq_len, action_dim = None, action_shape[1]
        # else:
        #     raise ValueError(f"Unexpected action shape: {action_shape}")
        # features = {
        #     "action": {"dtype": "float32", "shape": (action_dim,), "names": None},
        # }
        # if seq_len is not None:
        #     features["action_sequence"] = {"dtype": "float32", "shape": (seq_len, action_dim), "names": None}



        for cam_key in img_keys:
            features[f"observation.images.{cam_key}"] = {
                "dtype": "video",
                "shape": (3, H, W),  # 这里用 (C,H,W)，但实际写入 HWC 也会被接受
                "names": ["channels", "height", "width"],
            }
        # 创建数据集
        # dataset = LeRobotDataset.create(
        #     repo_id=repo_id,
        #     fps=fps,
        #     robot_type=robot_type,
        #     keys={
        #         "observation.images": list(img_keys),
        #         "action": primary_action_key
        #     },
        #     image_writer_threads=4,  # 并行编码加速
        #     local_dir=local_dir
        # )
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            robot_type=robot_type,
            features=features,
            root=None if local_dir is None else Path(local_dir) / repo_id,  # root 目录必须不存在（create 会 mkdir exist_ok=False）
            use_videos=True,
            image_writer_threads=4,
        )
        
        # 遍历所有demos
        for demo_idx, demo_key in enumerate(demo_keys):
            print(f"\n处理 {demo_key} ({demo_idx + 1}/{len(demo_keys)})")
            
            demo = f[f'data/{demo_key}']
            
            # 获取帧数
            num_frames = demo[f'obs/{img_keys[0]}'].shape[0]
            print(f"  帧数: {num_frames}")
            
            # 添加每一帧
            for frame_idx in range(num_frames):
                # 准备图像数据
                images = {}
                for cam_key in img_keys:
                    img_array = demo[f'obs/{cam_key}'][frame_idx]
                    # 确保是uint8格式 (H, W, C)
                    if img_array.dtype != np.uint8:
                        img_array = (img_array * 255).astype(np.uint8)
                    images[f"observation.images.{cam_key}"] = img_array
                
                # 准备动作数据
                # action = demo[primary_action_key][frame_idx]
                action_seq = demo[primary_action_key][frame_idx].astype(np.float32)   # (10,3)
                action = action_seq[0]                                                # (3,)
                # 如果动作是多步的，取第一步
                if len(action.shape) > 1:
                    action = action[0]  # 取第一个时间步
                
                # 添加帧
                # frame = {
                #     **images,
                #     "action": action,
                #     "action_sequence": action_seq,
                #     "task": task_name,
                #     # "timestamp": frame_idx / fps
                # }
                action_seq = np.asarray(demo[primary_action_key][frame_idx], dtype=np.float32)
                action = action_seq[0] if action_seq.ndim == 2 else action_seq

                frame = {
                    **images,
                    "action": action,
                    **({"action_sequence": action_seq} if action_seq.ndim == 2 else {}),
                    "task": task_name,
                }


                dataset.add_frame(frame)
                
                if (frame_idx + 1) % 100 == 0:
                    print(f"    已处理 {frame_idx + 1}/{num_frames} 帧")
            
            # 保存episode
            # dataset.save_episode(task=task_name)
            dataset.save_episode()
            print(f"  ✓ {demo_key} 已保存")
        
        # 完成并保存
        print("\n正在finalize数据集...")
        dataset.finalize()
        print("✓ 数据集已finalize")
        
        # 推送到Hub（如果需要）
        if push_to_hub:
            print(f"\n正在推送到 {repo_id}...")
            dataset.push_to_hub()
            print("✓ 已推送到Hub")
        
        print(f"\n✅ 转换完成！")
        print(f"   总episodes: {len(demo_keys)}")
        print(f"   保存位置: {local_dir or 'Hub缓存'}")


# ============= 批量转换所有数据集 =============

def convert_all_egomimic_datasets(
    data_dir: str = "/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic",
    output_dir: str = "./lerobot_datasets",
    username: str = "your_username",
    push_to_hub: bool = False
):
    """批量转换所有egomimic数据集"""
    
    datasets_config = [
        {
            "file": "bowlplace_human.hdf5",
            "repo_id": f"{username}/egomimic-bowlplace-human-v3",
            "task": "Place the bowl",
            "robot_type": "human"
        },
        {
            "file": "bowlplace_robot.hdf5",
            "repo_id": f"{username}/egomimic-bowlplace-robot-v3",
            "task": "Place the bowl",
            "robot_type": "robot"
        },
        {
            "file": "groceries_human.hdf5",
            "repo_id": f"{username}/egomimic-groceries-human-v3",
            "task": "Sort groceries",
            "robot_type": "human"
        },
        {
            "file": "groceries_robot.hdf5",
            "repo_id": f"{username}/egomimic-groceries-robot-v3",
            "task": "Sort groceries",
            "robot_type": "robot"
        },
        {
            "file": "smallclothfold_human.hdf5",
            "repo_id": f"{username}/egomimic-smallclothfold-human-v3",
            "task": "Fold small cloth",
            "robot_type": "human"
        },
        {
            "file": "smallclothfold_robot.hdf5",
            "repo_id": f"{username}/egomimic-smallclothfold-robot-v3",
            "task": "Fold small cloth",
            "robot_type": "robot"
        },
    ]
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for config in datasets_config:
        hdf5_path = Path(data_dir) / config["file"]
        
        if not hdf5_path.exists():
            print(f"⚠️  跳过 {config['file']} (文件不存在)")
            continue
        
        local_dir = Path(output_dir) / config["repo_id"].split("/")[-1]
        
        try:
            convert_egomimic_to_lerobot(
                hdf5_path=str(hdf5_path),
                repo_id=config["repo_id"],
                task_name=config["task"],
                fps=30,  # 根据实际情况调整
                robot_type=config["robot_type"],
                push_to_hub=push_to_hub,
                local_dir=str(local_dir)
            )
        except Exception as e:
            print(f"❌ 转换 {config['file']} 失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*60)
    print("所有数据集转换完成！")


# ============= 使用示例 =============

if __name__ == "__main__":
    # 方案1: 转换单个数据集
    # convert_egomimic_to_lerobot(
    #     hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/bowlplace_human.hdf5",
    #     repo_id="your_username/egomimic-bowlplace-human-v3",
    #     task_name="Place the bowl",
    #     fps=30,
    #     robot_type="human",
    #     push_to_hub=False,
    #     local_dir="./lerobot_datasets/bowlplace_human"
    # )
    # convert_egomimic_to_lerobot(
    #     hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/bowlplace_robot.hdf5",
    #     repo_id="your_username/egomimic-bowlplace-robot-v3",
    #     task_name="Place the bowl",
    #     fps=30,
    #     robot_type="robot",
    #     push_to_hub=False,
    #     local_dir="./lerobot_datasets/bowlplace_robot"
    # )
    convert_egomimic_to_lerobot(
        hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/groceries_human.hdf5",
        repo_id="your_username/egomimic-groceries-human-v3",
        task_name="Sort groceries",
        fps=30,
        robot_type="human",
        push_to_hub=False,
        local_dir="./lerobot_datasets/groceries_human"
    )
    # convert_egomimic_to_lerobot(
    #     hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/groceries_robot.hdf5",
    #     repo_id="your_username/egomimic-groceries-robot-v3",
    #     task_name="Sort groceries",
    #     fps=30,
    #     robot_type="robot",
    #     push_to_hub=False,
    #     local_dir="./lerobot_datasets/groceries_robot"
    # )
    # convert_egomimic_to_lerobot(
    #     hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/smallclothfold_human.hdf5",
    #     repo_id="your_username/egomimic-smallclothfold-human-v3",
    #     task_name="Fold small cloth",
    #     fps=30,
    #     robot_type="human",
    #     push_to_hub=False,
    #     local_dir="./lerobot_datasets/smallclothfold_human"
    # )
    # convert_egomimic_to_lerobot(
    #     hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/smallclothfold_robot.hdf5",
    #     repo_id="your_username/egomimic-smallclothfold-robot-v3",
    #     task_name="Fold small cloth",
    #     fps=30,
    #     robot_type="robot",
    #     push_to_hub=False,
    #     local_dir="./lerobot_datasets/smallclothfold_robot"
    # )
    
    # 方案2: 批量转换所有数据集
    # convert_all_egomimic_datasets(
    #     data_dir="/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic",
    #     output_dir="./lerobot_datasets",
    #     username="your_username",
    #     push_to_hub=False
    # )