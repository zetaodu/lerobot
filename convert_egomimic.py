import h5py
import numpy as np
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image
import torch
from lerobot.datasets.dataset_tools import merge_datasets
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
        repo_id: Hugging Face repo ID (e.g., "duzetao/dataset_name")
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
        
        # # 获取所有图像键
        # img_keys = [k for k in demo_0['obs'].keys() if "img" in k and not ("line" in k or "masked" in k or "mask" in k)]
        # print(f"检测到摄像头: {img_keys}")
        img_keys = ['front_img_1']
        
        # # 获取动作维度
        # action_keys = [k for k in demo_0.keys() if 'action' in k]
        # print(f"检测到动作键: {action_keys}")
        
        # # 选择主要的动作（优先选择不带_act后缀的）
        # primary_action_key = None
        # for key in ['actions_joints', 'actions_xyz']:
        #     if key in action_keys:
        #         primary_action_key = key
        #         break
        # if primary_action_key is None:
        #     primary_action_key = action_keys[0]
        # # if primary_action_key == 'actions_joints_act':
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

        # ee_pose_0 = np.asarray(demo_0["obs/ee_pose"][0], dtype=np.float32)
        # state_dim = int(ee_pose_0.shape[-1])  # 例如 7 / 6 / 16 等
        features = {
            "action": {"dtype": "float32", "shape": (6,), "names": None},
            # "action_sequence": {"dtype": "float32", "shape": (100, 6), "names": None},
            "action_sequence": {"dtype": "float32", "shape": (600,), "names": None},  # 100*6
            "observation.state": {"dtype": "float32", "shape": (6,), "names": None}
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
                ee_pose = np.asarray(demo["obs/ee_pose"][frame_idx], dtype=np.float32).reshape(-1)  # (6,)

                # ===== 在这里补 0，把 3 维动作扩成 6 维 =====
                def pad_to_6(x: np.ndarray) -> np.ndarray:
                    # x: (..., 3) -> (..., 6)，后3维补0
                    y = np.zeros((*x.shape[:-1], 6), dtype=np.float32)
                    y[..., :3] = x
                    return y

                # 单步 action: (3,) 或 (6,)
                if action.shape[-1] == 3:
                    action = pad_to_6(action)
                # 序列 action_seq: (T,3) 或 (T,6)
                if action_seq.ndim >= 2 and action_seq.shape[-1] == 3:
                    action_seq = pad_to_6(action_seq)
                if action_seq.ndim == 2:  # (100, 6)
                    action_seq = action_seq.reshape(-1)  # -> (600,)
                # ===== ee_pose 也补到 6 维 =====
                if ee_pose.shape[-1] == 3:
                    ee_pose = pad_to_6(ee_pose)
                # ======================================

                # frame = {
                #     **images,
                #     "action": action,
                #     **({"action_sequence": action_seq} if action_seq.ndim == 2 else {}),
                #     "task": task_name,
                # }
                frame = {
                    **images,
                    "observation.state": ee_pose,
                    "action": action,
                    # **({"action_sequence": action_seq} if action_seq.ndim == 2 else {}),
                    "action_sequence": action_seq,  # 现在是一维 600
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


def merge_egomimic_groups(
    base_dir: str = "./lerobot_datasets",
    username: str = "duzetao",
):
    """
    把三个 human 数据集合并成一个，把三个 robot 数据集合并成一个。
    假设前面已经用 convert_egomimic_to_lerobot 把 6 个 HDF5 都转好了。
    """
    # 注意：这里加上 username，这样 base 就是 ./lerobot_datasets/duzetao
    base = Path(base_dir) / username

    human_datasets = [
        LeRobotDataset(
            f"{username}/egomimic-bowlplace-human-v3",
            root=base / "egomimic-bowlplace-human-v3",
        ),
        LeRobotDataset(
            f"{username}/egomimic-groceries-human-v3",
            root=base / "egomimic-groceries-human-v3",
        ),
        LeRobotDataset(
            f"{username}/egomimic-smallclothfold-human-v3",
            root=base / "egomimic-smallclothfold-human-v3",
        ),
    ]

    robot_datasets = [
        LeRobotDataset(
            f"{username}/egomimic-bowlplace-robot-v3",
            root=base / "egomimic-bowlplace-robot-v3",
        ),
        LeRobotDataset(
            f"{username}/egomimic-groceries-robot-v3",
            root=base / "egomimic-groceries-robot-v3",
        ),
        LeRobotDataset(
            f"{username}/egomimic-smallclothfold-robot-v3",
            root=base / "egomimic-smallclothfold-robot-v3",
        ),
    ]

    # 合并 human -> ./lerobot_datasets/duzetao/egomimic-all-human-v3
    merged_human = merge_datasets(
        human_datasets,
        output_repo_id=f"{username}/egomimic-all-human-v3",
        output_dir=base / "egomimic-all-human-v3",
    )
    print("✅ merged human:", merged_human.root)

    # 合并 robot -> ./lerobot_datasets/duzetao/egomimic-all-robot-v3
    merged_robot = merge_datasets(
        robot_datasets,
        output_repo_id=f"{username}/egomimic-all-robot-v3",
        output_dir=base / "egomimic-all-robot-v3",
    )
    print("✅ merged robot:", merged_robot.root)

if __name__ == "__main__":
    # 方案1: 转换单个数据集
    convert_egomimic_to_lerobot(
        hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/bowlplace_human.hdf5",
        repo_id="duzetao/egomimic-bowlplace-human-v3",
        task_name="Place the bowl",
        fps=30,
        robot_type="human",
        push_to_hub=False,
        local_dir="./lerobot_datasets"
    )
    convert_egomimic_to_lerobot(
        hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/bowlplace_robot.hdf5",
        repo_id="duzetao/egomimic-bowlplace-robot-v3",
        task_name="Place the bowl",
        fps=30,
        robot_type="robot",
        push_to_hub=False,
        local_dir="./lerobot_datasets"
    )
    convert_egomimic_to_lerobot(
        hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/groceries_human.hdf5",
        repo_id="duzetao/egomimic-groceries-human-v3",
        task_name="Sort groceries",
        fps=30,
        robot_type="human",
        push_to_hub=False,
        local_dir="./lerobot_datasets"
    )
    convert_egomimic_to_lerobot(
        hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/groceries_robot.hdf5",
        repo_id="duzetao/egomimic-groceries-robot-v3",
        task_name="Sort groceries",
        fps=30,
        robot_type="robot",
        push_to_hub=False,
        local_dir="./lerobot_datasets"
    )
    convert_egomimic_to_lerobot(
        hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/smallclothfold_human.hdf5",
        repo_id="duzetao/egomimic-smallclothfold-human-v3",
        task_name="Fold small cloth",
        fps=30,
        robot_type="human",
        push_to_hub=False,
        local_dir="./lerobot_datasets"
    )
    convert_egomimic_to_lerobot(
        hdf5_path="/media/duzt/88B8CD0A191F3702/ubuntu22/egomimic/smallclothfold_robot.hdf5",
        repo_id="duzetao/egomimic-smallclothfold-robot-v3",
        task_name="Fold small cloth",
        fps=30,
        robot_type="robot",
        push_to_hub=False,
        local_dir="./lerobot_datasets"
    )
    
    # 再把三个 human 合成一个 + 三个 robot 合成一个
    merge_egomimic_groups(
        base_dir="./lerobot_datasets",
        username="duzetao",
    )

    # 方案2: 批量转换所有数据集
    # convert_all_egomimic_datasets(
    #     data_dir="/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic",
    #     output_dir="./lerobot_datasets",
    #     username="duzetao",
    #     push_to_hub=False
    # )



