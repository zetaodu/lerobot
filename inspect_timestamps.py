import numpy as np
import os

# --- 配置区域 ---
# 请将下面的路径替换为你本地 RH20T 数据集中任意一个 timestamps.npy 的实际路径
# 例如： "RH20T_cfg3/task_0001_.../cam_.../color/timestamps.npy"
file_path = "/media/duzt/88B8CD0A191F3702/h20t/RH20T_cfg3/task_0001_user_0016_scene_0001_cfg_0003_human/cam_036422060909/color/timestamps.npy" 
# ----------------

def inspect_npy(path):
    if not os.path.exists(path):
        print(f"错误: 找不到文件 {path}")
        return

    try:
        data = np.load(path)
        print(f"====== 分析文件: {os.path.basename(path)} ======")
        print(f"1. 数据形状 (Shape): {data.shape}")
        print(f"2. 数据类型 (Dtype): {data.dtype}")
        
        # 打印部分数据
        print(f"3. 前 10 个数值: {data[:10]}")
        print(f"4. 后 5 个数值:  {data[-5:]}")
        
        # 基础统计分析
        if len(data) > 1:
            diffs = np.diff(data)
            avg_dt = np.mean(diffs)
            print(f"5. 平均帧间隔 (dt): {avg_dt:.6f}")
            print(f"   (推测帧率 FPS ≈ {1/avg_dt:.2f} if unit is seconds)")
            print(f"6. 最小值: {np.min(data)}")
            print(f"7. 最大值: {np.max(data)}")
            
            # 推测单位
            if np.min(data) > 1600000000: # 类似于当前的 Unix 时间戳
                print(">>> 推测：这是绝对时间戳 (Unix Timestamp)")
            elif avg_dt < 1.0:
                print(">>> 推测：单位可能是 '秒'")
            elif avg_dt > 20: # 比如 33ms -> 33000us
                print(">>> 推测：单位可能是 '毫秒' 或 '微秒'，或者是整数索引")
        
    except Exception as e:
        print(f"读取出错: {e}")

if __name__ == "__main__":
    inspect_npy(file_path)