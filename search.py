import h5py
import numpy as np

def explore_full_structure(filepath, label="文件"):
    """完整探索HDF5文件的所有内容"""
    print(f"\n{'='*70}")
    print(f"完整结构分析 - {label}")
    print(f"{'='*70}")
    
    with h5py.File(filepath, 'r') as f:
        print(f"\n🔍 顶层键 (Top-level keys):")
        for key in f.keys():
            print(f"  - {key} (类型: {type(f[key]).__name__})")
        
        # 递归打印完整结构
        print(f"\n🌳 完整文件树状结构:")
        def print_tree(name, obj, indent=0):
            prefix = "  " * indent
            if isinstance(obj, h5py.Group):
                print(f"{prefix}📁 {name}/")
                # 打印这个组的所有子项
                try:
                    for key in obj.keys():
                        print_tree(key, obj[key], indent + 1)
                except:
                    pass
            elif isinstance(obj, h5py.Dataset):
                print(f"{prefix}📄 {name} -> shape: {obj.shape}, dtype: {obj.dtype}")
        
        for key in f.keys():
            print_tree(key, f[key], 0)
        
        # 特别查看data组下的所有内容
        if 'data' in f:
            print(f"\n📊 'data' 组下的所有键:")
            data_keys = list(f['data'].keys())
            print(f"  总共 {len(data_keys)} 个键:")
            for key in sorted(data_keys):
                item = f[f'data/{key}']
                if isinstance(item, h5py.Group):
                    # 统计这个demo有多少帧
                    if 'obs' in item:
                        obs_keys = list(item['obs'].keys())
                        if obs_keys:
                            first_obs = item[f'obs/{obs_keys[0]}']
                            if hasattr(first_obs, 'shape'):
                                num_frames = first_obs.shape[0]
                                print(f"    {key}: {num_frames} 帧")
                            else:
                                print(f"    {key}: (Group)")
                        else:
                            print(f"    {key}: (空Group)")
                    else:
                        print(f"    {key}: (Group，无obs)")
                elif isinstance(item, h5py.Dataset):
                    print(f"    {key}: Dataset {item.shape}")

# 分析机器人数据文件
robot_file = '/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic/bowlplace_robot.hdf5'
explore_full_structure(robot_file, "机器人数据")

# 也看看人类数据的完整结构做对比
human_file = '/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic/bowlplace_human.hdf5'
explore_full_structure(human_file, "人类数据")