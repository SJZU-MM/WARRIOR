import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch import nn

def calculate_dhash(frame, hash_size=8):
    frame = frame.permute(1, 2, 0).cpu().numpy()
    frame = (frame * 255).astype('uint8')
    image = Image.fromarray(frame).convert('L')  # Convert to grayscale
    image = image.resize((hash_size + 1, hash_size), Image.BILINEAR)

    pixels = np.array(image)
    diff = pixels[:, 1:] > pixels[:, :-1]
    dhash = torch.tensor(diff.flatten(), dtype=torch.float32)

    return dhash

def calculate_frame_dhashes(frames, hash_size=8):
    dhashes = torch.stack([calculate_dhash(frame, hash_size) for frame in frames])
    return dhashes

def calculate_brightness(frames):
    R = frames[:, 0, :, :]
    G = frames[:, 1, :, :]
    B = frames[:, 2, :, :]

    grayscale = 0.299 * R + 0.587 * G + 0.114 * B
    brightness = grayscale.mean(dim=[1, 2])

    return brightness

def calculate_cosine_similarity(tensor1, tensor2):
    tensor1_norm = F.normalize(tensor1, p=2, dim=-1)
    tensor2_norm = F.normalize(tensor2, p=2, dim=-1)
    return torch.sum(tensor1_norm * tensor2_norm, dim=-1)




def calculate_frame_differences(video_features, brightness, frame_dhashes):
    batch_size, num_frames, feature_dim = video_features.shape
    feature_similarity = calculate_cosine_similarity(video_features[:, 1:, :], video_features[:, :-1, :])
    dhash_similarity = calculate_cosine_similarity(frame_dhashes[:, 1:, :], frame_dhashes[:, :-1, :])
    dhash_similarity = dhash_similarity.to(feature_similarity.device)
    brightness_changes = torch.abs(brightness[:, 1:] - brightness[:, :-1])
    # feature_differences = torch.norm(video_features[:, 1:, :] - video_features[:, :-1, :], dim=-1)
    # dhash_differences = torch.norm(frame_dhashes[:, 1:, :] - frame_dhashes[:, :-1, :], dim=-1)
    # dhash_differences = dhash_differences.to(feature_differences.device)
    # brightness_changes = torch.abs(brightness[:, 1:] - brightness[:, :-1])

    alpha = 0.1  # Weight for dHash changes
    beta = 1  # Weight for brightness changes
    differences =  100*(1 - feature_similarity) + 100*alpha * (1 - dhash_similarity) + beta * brightness_changes



    # differences = feature_differences + alpha * dhash_differences + beta * brightness_changes

    return differences

def get_threshold(differences, k=2):
    sorted_diffs, _ = torch.sort(differences, dim=-1, descending=True)
    return sorted_diffs[:, k - 1]

def segment_video(video_features, differences, threshold, num_views=3):
    batch_size, num_frames, feature_dim = video_features.shape
    segmented_features = []

    for i in range(batch_size):
        segments = []
        start = 0
        segment_count = 0
        segment_lengths = []

        for j in range(num_frames - 1):
            if differences[i, j] >= threshold[i] and segment_count < num_views - 1:
                segments.append(video_features[i, start:j + 1])
                segment_lengths.append(j + 1 - start)
                start = j + 1
                segment_count += 1

        segments.append(video_features[i, start:])
        segment_lengths.append(num_frames - start)

        while len(segments) < num_views:
            max_length_idx = torch.tensor(segment_lengths).argmax().item()
            segments.append(segments[max_length_idx])
            segment_lengths.append(segment_lengths[max_length_idx])

        segmented_features.append(segments)

    return segmented_features

def calculate_l1_norm(f):
    f_norm = torch.norm(f, p=2, dim=-1, keepdim=True)
    f = f / (f_norm + 1e-9)
    return f

def EM_RBF(mu, x, iter):
    norm_x = calculate_l1_norm(x)
    for _ in range(iter):
        norm_mu = calculate_l1_norm(mu)
        sigma = 1.2
        latent_z = F.softmax(-0.5 * ((norm_mu[:, :, None, :] - norm_x[:, None, :, :]) ** 2).sum(-1) / sigma ** 2, dim=1)
        norm_latent_z = latent_z / (latent_z.sum(dim=-1, keepdim=True) + 1e-9)
        mu = torch.einsum('nkt,ntd->nkd', [norm_latent_z, x])
    return mu

def process_segment_with_emattn(segment, num_views=3, iter=8):
    num_frames, feature_dim = segment.shape

    n_visual_mu = 4
    vid_mu = nn.Parameter(torch.randn(1, n_visual_mu, feature_dim))
    vid_mu = vid_mu.to(segment.device)
    segment = segment.unsqueeze(0)

    mu = EM_RBF(vid_mu, segment, iter)
    # print("mu", mu.shape)

    return mu

def multi_view_video_features(video_features, frames):
    assert not torch.isnan(video_features).any(), "Input video features contain NaNs"
    assert not torch.isinf(video_features).any(), "Input video features contain Infs"

    batch_size, num_frames, feature_dim = video_features.shape
    frame_dhashes = calculate_frame_dhashes(frames).view(batch_size, num_frames, -1)
    brightness = calculate_brightness(frames).view(batch_size, num_frames)
    differences = calculate_frame_differences(video_features, brightness, frame_dhashes)

    assert not torch.isnan(differences).any(), "Differences contain NaNs"
    assert not torch.isinf(differences).any(), "Differences contain Infs"

    threshold = get_threshold(differences)
    assert not torch.isnan(threshold).any(), "Threshold contains NaNs"
    assert not torch.isinf(threshold).any(), "Threshold contains Infs"

    segmented_features = segment_video(video_features, differences, threshold, num_views=3)

    final_features = []
    for segments in segmented_features:
        segment_representations = [process_segment_with_emattn(segment) for segment in segments]
        final_features.append(torch.stack(segment_representations))

    final_features = torch.stack(final_features)
    # print("final_features", final_features.shape)
    # inal_features torch.Size([10, 3, 1, 4, 512])
    final_features=final_features.squeeze(2)
    final_features=final_features.mean(2)
    assert not torch.isnan(final_features).any(), "Final features contain NaNs"
    assert not torch.isinf(final_features).any(), "Final features contain Infs"

    return final_features
