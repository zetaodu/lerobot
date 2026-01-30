from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets

base = Path("/media/duzt/88B8CD0A191F3702/ubuntu22/lerobot_hf/lerobot/lerobot_datasets_unified/your_username")

datasets = [
    LeRobotDataset("your_username/egomimic-bowlplace-human-v3", root=base / "egomimic-bowlplace-human-v3"),
    LeRobotDataset("your_username/egomimic-groceries-human-v3", root=base / "egomimic-groceries-human-v3"),
    LeRobotDataset("your_username/egomimic-smallclothfold-human-v3", root=base / "egomimic-smallclothfold-human-v3"),
]

merged = merge_datasets(
    datasets,
    output_repo_id="your_username/egomimic-all-human-v3",
    output_dir=base / "egomimic-all-human-v3",
)

print("done:", merged.root)