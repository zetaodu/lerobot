"""
Explore HDF5 file structure for human and robot data
"""

import h5py
import numpy as np
from pathlib import Path


def print_hdf5_structure(hdf5_path: Path, max_depth: int = 5):
    """
    递归打印 HDF5 文件的完整结构
    
    Args:
        hdf5_path: HDF5 文件路径
        max_depth: 最大递归深度
    """
    print("=" * 80)
    print(f"HDF5 File: {hdf5_path.name}")
    print("=" * 80)
    
    def print_attrs(name, obj):
        """打印对象的属性"""
        if len(obj.attrs) > 0:
            print(f"  {'  ' * (name.count('/'))}- Attributes:")
            for key, val in obj.attrs.items():
                print(f"  {'  ' * (name.count('/') + 1)}{key}: {val}")
    
    def print_item(name, obj, depth=0):
        """递归打印项目"""
        if depth > max_depth:
            return
        
        indent = "  " * depth
        
        if isinstance(obj, h5py.Dataset):
            # 数据集
            print(f"{indent}📊 {name.split('/')[-1]}: shape={obj.shape}, dtype={obj.dtype}")
            
            # 如果是图像数据，打印值范围
            if obj.dtype in [np.uint8, np.float32, np.float64] and len(obj.shape) >= 2:
                if obj.size > 0:
                    try:
                        sample = obj[0] if len(obj.shape) > 0 else obj[()]
                        print(f"{indent}   First value shape: {sample.shape if hasattr(sample, 'shape') else 'scalar'}")
                        if hasattr(sample, 'min'):
                            print(f"{indent}   Value range: [{sample.min():.3f}, {sample.max():.3f}]")
                    except Exception as e:
                        print(f"{indent}   (Cannot read sample: {e})")
            
            print_attrs(name, obj)
            
        elif isinstance(obj, h5py.Group):
            # 组/文件夹
            print(f"{indent}📁 {name.split('/')[-1]}/ (group)")
            print_attrs(name, obj)
    
    with h5py.File(hdf5_path, 'r') as f:
        print(f"\n🗂️  Root level keys: {list(f.keys())}\n")
        f.visititems(print_item)
    
    print("\n" + "=" * 80 + "\n")


def explore_demo_structure(hdf5_path: Path, demo_name: str = "demo_0"):
    """
    详细探索单个 demo 的结构
    
    Args:
        hdf5_path: HDF5 文件路径
        demo_name: demo 名称
    """
    print("=" * 80)
    print(f"Detailed structure of '{demo_name}' in {hdf5_path.name}")
    print("=" * 80)
    
    with h5py.File(hdf5_path, 'r') as f:
        if demo_name not in f:
            print(f"❌ Demo '{demo_name}' not found!")
            print(f"Available demos: {[k for k in f.keys() if k.startswith('demo_')]}")
            return
        
        demo = f[demo_name]
        
        # 打印 demo 属性
        print(f"\n📌 Demo attributes:")
        if len(demo.attrs) > 0:
            for key, val in demo.attrs.items():
                print(f"   {key}: {val}")
        else:
            print("   (No attributes)")
        
        # 打印 demo 内容
        print(f"\n📂 Demo contents:")
        for key in demo.keys():
            item = demo[key]
            if isinstance(item, h5py.Dataset):
                print(f"   📊 {key}: shape={item.shape}, dtype={item.dtype}")
            elif isinstance(item, h5py.Group):
                print(f"   📁 {key}/ (group)")
        
        # 如果有 obs 组，详细打印
        if 'obs' in demo:
            print(f"\n👁️  Observations (obs):")
            obs_group = demo['obs']
            
            for obs_key in obs_group.keys():
                obs_data = obs_group[obs_key]
                print(f"   - {obs_key}: shape={obs_data.shape}, dtype={obs_data.dtype}")
                
                # 打印第一个值的示例
                if obs_data.size > 0:
                    try:
                        first_val = obs_data[0]
                        if hasattr(first_val, 'shape'):
                            print(f"     First value shape: {first_val.shape}")
                        else:
                            print(f"     First value: {first_val}")
                        
                        # 如果看起来像图像数据
                        if len(obs_data.shape) == 4 and obs_data.dtype == np.uint8:
                            print(f"     ✓ This looks like image data! (N, H, W, C) or (N, C, H, W)")
                            
                            # 检查是否是视频数据
                            sample_img = obs_data[0]
                            if sample_img.max() > 1:  # 如果值范围在 0-255
                                print(f"     Value range: [0, 255] (uint8 images)")
                            
                        # 打印值范围
                        if obs_data.dtype in [np.float32, np.float64, np.int32, np.int64]:
                            print(f"     Value range: [{obs_data[:].min():.3f}, {obs_data[:].max():.3f}]")
                            
                    except Exception as e:
                        print(f"     (Cannot read sample: {e})")
        
        # 如果有 actions，打印
        if 'actions' in demo:
            print(f"\n🎯 Actions:")
            actions_data = demo['actions']
            print(f"   shape={actions_data.shape}, dtype={actions_data.dtype}")
        
        # 查找所有可能的 action 相关字段
        action_keys = [k for k in demo.keys() if 'action' in k.lower()]
        if action_keys:
            print(f"\n🎯 Action-related fields:")
            for key in action_keys:
                data = demo[key]
                print(f"   - {key}: shape={data.shape}, dtype={data.dtype}")


def find_front_camera(hdf5_path: Path):
    """
    查找所有可能的前置/ego 相机视角
    
    Args:
        hdf5_path: HDF5 文件路径
    """
    print("=" * 80)
    print(f"Searching for front/ego camera views in {hdf5_path.name}")
    print("=" * 80)
    
    camera_keywords = ['front', 'ego', 'head', 'main', 'primary', 'cam', 'image', 'img']
    
    with h5py.File(hdf5_path, 'r') as f:
        demos = [k for k in f.keys() if k.startswith('demo_')]
        
        if not demos:
            print("❌ No demos found!")
            return
        
        # 检查第一个 demo
        demo_name = demos[0]
        demo = f[demo_name]
        
        print(f"\n🔍 Searching in '{demo_name}'...\n")
        
        # 查找 obs 组中的相机
        if 'obs' in demo:
            obs_group = demo['obs']
            obs_keys = list(obs_group.keys())
            
            print(f"All observation keys ({len(obs_keys)}):")
            for key in obs_keys:
                print(f"  - {key}")
            
            print(f"\n📷 Potential camera/image fields:")
            camera_fields = []
            
            for key in obs_keys:
                # 检查是否包含相机关键词
                is_camera = any(keyword in key.lower() for keyword in camera_keywords)
                
                # 检查数据形状（图像通常是 4D）
                data = obs_group[key]
                is_image_shape = len(data.shape) == 4 and data.dtype == np.uint8
                
                if is_camera or is_image_shape:
                    camera_fields.append(key)
                    print(f"  ✓ {key}: shape={data.shape}, dtype={data.dtype}")
                    
                    # 检查是否是 front 视角
                    if 'front' in key.lower():
                        print(f"    >>> This is likely the FRONT camera! <<<")
                    elif 'ego' in key.lower() or 'head' in key.lower():
                        print(f"    >>> This is likely the EGO camera! <<<")
            
            if not camera_fields:
                print("  ❌ No camera fields found!")
            else:
                print(f"\n✅ Found {len(camera_fields)} potential camera field(s)")
                print(f"\nRecommended camera field: '{camera_fields[0]}'")
        
        else:
            print("❌ No 'obs' group found in demo!")


def main():
    """主函数"""
    # 文件路径
    DATA_DIR = Path("/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/egomimic")
    HUMAN_DATA_PATH = DATA_DIR / "bowlplace_human.hdf5"
    ROBOT_DATA_PATH = DATA_DIR / "bowlplace_robot.hdf5"
    
    # 1. 打印完整结构
    print("\n" + "🔎" * 40)
    print("STEP 1: Complete HDF5 Structure")
    print("🔎" * 40 + "\n")
    
    if HUMAN_DATA_PATH.exists():
        print_hdf5_structure(HUMAN_DATA_PATH, max_depth=3)
    else:
        print(f"❌ File not found: {HUMAN_DATA_PATH}")
    
    if ROBOT_DATA_PATH.exists():
        print_hdf5_structure(ROBOT_DATA_PATH, max_depth=3)
    else:
        print(f"❌ File not found: {ROBOT_DATA_PATH}")
    
    # 2. 详细探索第一个 demo
    print("\n" + "🔍" * 40)
    print("STEP 2: Detailed Demo Structure")
    print("🔍" * 40 + "\n")
    
    if HUMAN_DATA_PATH.exists():
        explore_demo_structure(HUMAN_DATA_PATH, demo_name="demo_0")
    
    if ROBOT_DATA_PATH.exists():
        explore_demo_structure(ROBOT_DATA_PATH, demo_name="demo_0")
    
    # 3. 查找前置相机
    print("\n" + "📷" * 40)
    print("STEP 3: Find Front/Ego Camera")
    print("📷" * 40 + "\n")
    
    if HUMAN_DATA_PATH.exists():
        find_front_camera(HUMAN_DATA_PATH)
    
    if ROBOT_DATA_PATH.exists():
        find_front_camera(ROBOT_DATA_PATH)


if __name__ == "__main__":
    main()