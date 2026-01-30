import h5py
import numpy as np

def analyze_hdf5_structure(filepath, label="文件"):
    """深入分析HDF5文件的结构，特别关注video数量和长度"""
    print(f"\n{'='*60}")
    print(f"分析 {label}: {filepath}")
    print(f"{'='*60}")
    
    with h5py.File(filepath, 'r') as f:
        # 1. 统计有多少个demo
        demo_keys = [k for k in f['data'].keys() if k.startswith('demo_')]
        print(f"\n📊 Demo 总数: {len(demo_keys)}")
        
        # 2. 遍历每个demo，查看视频长度
        print(f"\n🎥 各个Demo的详细信息:")
        print(f"{'Demo':<15} {'帧数':<10} {'视频键':<30} {'视频形状'}")
        print("-" * 80)
        
        total_frames = 0
        for demo_key in sorted(demo_keys):
            demo = f[f'data/{demo_key}']
            
            # 找到所有包含图像的键（通常以img结尾或包含image）
            img_keys = [k for k in demo['obs'].keys() if 'img' in k or 'image' in k]
            
            if img_keys:
                # 用第一个图像键来确定帧数
                first_img_key = img_keys[0]
                img_data = demo[f'obs/{first_img_key}']
                num_frames = img_data.shape[0]
                total_frames += num_frames
                
                print(f"{demo_key:<15} {num_frames:<10} {first_img_key:<30} {img_data.shape}")
                
                # 如果有多个摄像头，显示其他的
                for other_key in img_keys[1:]:
                    other_img = demo[f'obs/{other_key}']
                    print(f"{'':15} {'':10} {other_key:<30} {other_img.shape}")
        
        print("-" * 80)
        print(f"总帧数: {total_frames}")
        
        # 3. 检查动作数据
        print(f"\n🎮 动作数据信息:")
        demo_0 = f['data/demo_0']
        action_keys = [k for k in demo_0.keys() if 'action' in k]
        for action_key in action_keys:
            action_data = demo_0[action_key]
            print(f"  {action_key}: {action_data.shape} (dtype: {action_data.dtype})")
        
        # 4. 查看文件大小相关信息
        print(f"\n💾 存储信息:")
        if img_keys and len(demo_keys) > 0:
            sample_img = f[f'data/demo_0/obs/{img_keys[0]}']
            bytes_per_frame = sample_img.dtype.itemsize * np.prod(sample_img.shape[1:])
            print(f"  单帧图像大小: ~{bytes_per_frame / 1024:.2f} KB")
            print(f"  预估视频数据总大小: ~{bytes_per_frame * total_frames / (1024**3):.2f} GB")

# 分析两个文件
human_file = '/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic/bowlplace_human.hdf5'  
robot_file = '/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic/bowlplace_robot.hdf5'

analyze_hdf5_structure(human_file, "人类数据")
analyze_hdf5_structure(robot_file, "机器人数据")

# 对比总结
print(f"\n{'='*60}")
print("📋 对比总结")
print(f"{'='*60}")
print("可能的原因:")
print("1. 机器人demo数量少但每个demo很长（长时间录制）")
print("2. 人类demo数量多但每个demo较短（多次短录制）")
print("3. 两者的帧率可能不同")
print("4. 图像分辨率或压缩方式可能不同")