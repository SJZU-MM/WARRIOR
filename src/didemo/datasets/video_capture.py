import cv2
import random
import numpy as np
import torch


class VideoCapture:

    @staticmethod
    def load_frames_from_video(video_path, num_frames, sample='rand'):
        """
            video_path: str/os.path
            num_frames: int - number of frames to sample
            sample: 'rand' | 'uniform' how to sample
            returns: frames: torch.tensor of stacked sampled video frames
                             of dim (num_frames, C, H, W)
                     idxs: list(int) indices of where the frames where sampled
        """
        cap = cv2.VideoCapture(video_path)
        assert (cap.isOpened()), video_path
        vlen = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        acc_samples = min(num_frames, vlen)
        intervals = np.linspace(start=0, stop=vlen, num=acc_samples + 1).astype(int)
        ranges = []

        for idx, interv in enumerate(intervals[:-1]):
            ranges.append((interv, intervals[idx + 1] - 1))
        if sample == 'rand':
            frame_idxs = [random.choice(range(x[0], x[1])) for x in ranges]
        else:
            frame_idxs = [(x[0] + x[1]) // 2 for x in ranges]

        frames = []
        for index in frame_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ret, frame = cap.read()
            if not ret:
                n_tries = 5
                for _ in range(n_tries):
                    ret, frame = cap.read()
                    if ret:
                        break
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = torch.from_numpy(frame)
                frame = frame.permute(2, 0, 1)
                frames.append(frame)
            else:
                raise ValueError

        while len(frames) < num_frames:
            frames.append(frames[-1].clone())

        frames = torch.stack(frames).float() / 255
        cap.release()
        return frames, frame_idxs
    @staticmethod
    def load_frames_from_segment(video_path, num_frames, start_time, end_time,sample='rand'):
        """
        video_path: str/os.path
        num_frames: int - number of frames to sample
        start_time: float - start time of segment in seconds
        end_time: float - end time of segment in seconds
        sample: 'rand' | 'uniform' how to sample
        returns: frames: torch.tensor of stacked sampled video frames
                         of dim (num_frames, C, H, W)
                 idxs: list(int) indices of where the frames were sampled
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise Exception(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        # vlen = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            count += 1

        end_frame = min(int(end_time * fps), count)  # 获取视频的实际结束帧
        # print(video_path,"end_time", end_time, "end_time*fps", end_time * fps, "count", count, "end_frame", end_frame)

        acc_samples = min(num_frames, end_frame)
        intervals = np.linspace(start=0, stop=end_frame, num=acc_samples + 1).astype(int)
        ranges = []

        for idx, interv in enumerate(intervals[:-1]):
            ranges.append((interv, intervals[idx + 1] - 1))

        if sample == 'rand':
            frame_idxs = [random.choice(range(x[0], x[1] + 1)) for x in ranges]
        else:
            frame_idxs = [(x[0] + x[1]) // 2 for x in ranges]

        frames = []
        for index in frame_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ret, frame = cap.read()
            if not ret:
                n_tries = 5
                for _ in range(n_tries):
                    ret, frame = cap.read()
                    if ret:
                        break
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = torch.from_numpy(frame)
                frame = frame.permute(2, 0, 1)
                frames.append(frame)
            else:
                print(f"Failed to read frame at index {index} in video {video_path}.")
                raise ValueError(f"Failed to read frame at index {index} in video {video_path}.")

        while len(frames) < num_frames:
            frames.append(frames[-1].clone())

        frames = torch.stack(frames).float() / 255
        cap.release()
        return frames, frame_idxs