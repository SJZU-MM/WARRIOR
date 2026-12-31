import os
import numpy as np
import json
from torch.utils.data import Dataset
from config.base_config import Config
from datasets.video_capture import VideoCapture
import torch

class DIDEMODataset(Dataset):
    """
    自定义数据集类，用于从 DIDEMO 数据集中加载视频和字幕。

    参数:
        config (Config): 数据集参数的配置对象。
        split_type (str): 数据集划分类型，可以是 'train'（训练集）、'val'（验证集）或 'test'（测试集）。默认值为 'train'。
        img_transforms (callable, optional): 要应用于视频帧的转换。默认值为 None。
    """

    def __init__(self, config: Config, split_type='train', img_transforms=None):
        self.config = config
        self.videos_dir = config.videos_dir
        self.videos_dir2 = 'data/didemo/cache'

        self.img_transforms = img_transforms
        self.split_type = split_type
        self.exclude_ids = [
            "12090392@N02_13482799053_87ef417396",
            "37996615073@N01_3336195519_579ea4136c",
            "29812295@N07_6093883918_0e9fb3d764",
            "33195950@N00_7349648576_18848ca0f7",
            "44124421772@N01_2867159874_e39e716b7e",
            "9161595@N03_6019640821_67dcbb6797",
            "58773213@N00_3727553755_cbb12bf1ae",
            "59627558@N00_4659075184_253744838b",
            "73858264@N00_5714645478_f5b65214b4",
            "71701932@N00_3326901843_c126d74aac",
            "85154009@N00_3183361585_1c1c1143aa",
            "10279741@N00_6757697855_6f83d834a2",
            "64015205@N00_3934026744_6e1ca97e3b",
            "77807177@N00_5753455690_1e04ccb364"
        ]

        video_id_path_dict = {
            "train": 'data/didemo/train_list.txt',
            "val": 'data/didemo/val_list.txt',
            "test": 'data/didemo/test_list.txt'
        }
        video_json_path_dict = {
            "train": 'data/didemo/train_data.json',
            "val": 'data/didemo/val_data.json',
            "test": 'data/didemo/test_data.json'
        }

        # 加载视频 ID
        try:
            with open(video_id_path_dict[self.split_type], 'r') as fp:
                video_ids = [itm.strip() for itm in fp.readlines()]
        except FileNotFoundError as e:
            raise FileNotFoundError(f"文件 {video_id_path_dict[self.split_type]} 未找到。") from e

        # 移除在排除列表中的 ID
        video_ids = [vid for vid in video_ids if not any(exclude_id in vid for exclude_id in self.exclude_ids)]
        print(f"过滤后的视频 ID 数量: {len(video_ids)}")

        # 加载视频字幕
        caption_dict = {}
        try:
            with open(video_json_path_dict[self.split_type], 'r') as f:
                json_data = json.load(f)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"文件 {video_json_path_dict[self.split_type]} 未找到。") from e

        for itm in json_data:
            description = itm["description"]
            times = itm["times"]
            video = itm["video"]
            if video not in video_ids:
                continue
            start_ = np.mean([t_[0] for t_ in times]) * 5
            end_ = (np.mean([t_[1] for t_ in times]) + 1) * 5
            if video in caption_dict:
                caption_dict[video]["start"].append(start_)
                caption_dict[video]["end"].append(end_)
                caption_dict[video]["text"].append(description)
                caption_dict[video]["caption_length"] += 1
            else:
                caption_dict[video] = {
                    "start": [start_],
                    "end": [end_],
                    "text": [description],
                    "caption_length": 1
                }

        for k_ in caption_dict.keys():
            caption_dict[k_]["start"] = [0]
            caption_dict[k_]["end"] = [31]  # 所有视频截断到 31 秒。
            caption_dict[k_]["text"] = [" ".join(caption_dict[k_]["text"])]

        self.caption_dict = caption_dict
        self.video_ids = list(set(video_ids) & set(self.caption_dict.keys()))

        self.iter2video_pairs_dict = {}
        for video_id in self.caption_dict.keys():
            if video_id not in self.video_ids:
                continue
            n_caption = len(self.caption_dict[video_id]['start'])

            for sub_id in range(n_caption):
                self.iter2video_pairs_dict[len(self.iter2video_pairs_dict)] = (video_id, sub_id)

        print(f"iter2video_pairs_dict 中的条目数: {len(self.iter2video_pairs_dict)}")
        print(f"{self.split_type} 数据集中的条目数: {len(self.video_ids)}")

    def __getitem__(self, index):
        video_path, caption, video_id, start, end = self._get_vidpath_and_caption_by_index(index)
        save_path = os.path.join(self.videos_dir, f"{video_id}.pt")
        save_path2 = os.path.join(self.videos_dir2, f"{video_id}.pt")

        # print("save_path",save_path)


        # Check if the preprocessed video file exists
        if os.path.exists(save_path):
            imgs = torch.load(save_path)
        else:
            print(video_id,"===================not exist pt====================")
            imgs, idxs = VideoCapture.load_frames_from_segment(
                video_path,
                self.config.num_frames,
                start,
                end,
                self.config.video_sample_type
            )

            if self.img_transforms is not None:
                imgs = self.img_transforms(imgs)

            # Save the preprocessed video frames to a .pt file for future use
            os.makedirs(self.videos_dir2, exist_ok=True)
            torch.save(imgs, save_path2)

        return {
            'video_id': video_id,
            'video': imgs,
            'text': caption,
        }

    def __len__(self):
        return len(self.iter2video_pairs_dict)

    def _get_vidpath_and_caption_by_index(self, index):
        video_id, sub_id = self.iter2video_pairs_dict[index]
        caption = self.caption_dict[video_id]["text"][sub_id]
        start = self.caption_dict[video_id]["start"][sub_id]
        end = self.caption_dict[video_id]["end"][sub_id]
        video_path = os.path.join(self.videos_dir, video_id + '.mp4')
        return video_path, caption, video_id, start, end
