import numpy as np
import torch
import torch.nn.functional as F
import scipy.stats

"""
方案1 取最大值
"""




# def sim_matrix_training(text_embeds, vid_embeds_pooled, pooling_type):
#     """
#     Computes the similarity matrix using pooled video frames
#
#     Output
#         sims: num_texts x num_vids
#     """
#     text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
#     vid_embeds_pooled = vid_embeds_pooled / vid_embeds_pooled.norm(dim=-1, keepdim=True)
#     a, b, c = text_embeds.shape
#     a1, b1, c1 = vid_embeds_pooled.shape
#     text_embeds = text_embeds.reshape(a * b, c)
#     vid_embeds_pooled = vid_embeds_pooled.reshape(a1 * b1, c)
#     # text_embeds=text_embeds.mean(dim=1)
#     # vid_embeds_pooled=vid_embeds_pooled.mean(dim=1)
#     sims = torch.mm(text_embeds, vid_embeds_pooled.t())
#
#     B = sims.view(a, b, a, b1).transpose(1, 2).reshape(a, a, b, b1)
#
#     C = torch.max(torch.max(B, dim=2)[0], dim=2)[0]
#     sims = C
#
#
#     return sims

def sim_matrix_training(text_embeds, vid_embeds_pooled, pooling_type):
    """
    Computes the similarity matrix using pooled video frames.

    Args:
        text_embeds: Tensor of shape [num_samples, num_text_views, feature_dim]
        vid_embeds_pooled: Tensor of shape [num_samples, num_vid_views, feature_dim]

    Returns:
        sims: Tensor of shape [num_samples, num_samples]
    """
    num_samples, num_text_views, feature_dim = text_embeds.shape
    num_samples, num_vid_views, feature_dim = vid_embeds_pooled.shape

    # Normalize embeddings
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
    vid_embeds_pooled = vid_embeds_pooled / vid_embeds_pooled.norm(dim=-1, keepdim=True)

    # Reshape embeddings
    text_embeds = text_embeds.reshape(num_samples * num_text_views, feature_dim)
    vid_embeds_pooled = vid_embeds_pooled.reshape(num_samples * num_vid_views, feature_dim)

    # Compute similarity matrix
    sims = torch.mm(text_embeds, vid_embeds_pooled.t())

    # Reshape similarity matrix to [num_samples, num_text_views, num_samples, num_vid_views]
    sims = sims.view(num_samples, num_text_views, num_samples, num_vid_views)

    # Transpose and reshape to [num_samples, num_samples, num_text_views, num_vid_views]
    sims = sims.permute(0, 2, 1, 3)

    # Calculate max values for text views and video views
    max_vid_sims = torch.max(sims, dim=2)[0]
    # print(max_vid_sims.shape)
    max_text_sims = torch.max(sims, dim=3)[0]

    # Compute the mean of the max values
    mean_text_sims = max_text_sims.mean(dim=2)
    mean_vid_sims = max_vid_sims.mean(dim=2)

    # Combine the means to get the final similarity matrix
    final_sims = (mean_text_sims + mean_vid_sims) / 2

    return final_sims



def sim_matrix_inference(text_embeds_per_video_id, vid_embeds_pooled_per_video_id, pooling_type):
    """
    Computes the similarity matrix using pooled video frames using all texts per video

    Output
        sims: num_vids x max_text_per_vid x num_vids
    """
    text_embeds_per_video_id = text_embeds_per_video_id / text_embeds_per_video_id.norm(dim=-1, keepdim=True)
    vid_embeds_pooled_per_video_id = vid_embeds_pooled_per_video_id / vid_embeds_pooled_per_video_id.norm(dim=-1,
                                                                                                          keepdim=True)

    if pooling_type == 'avg':
        # text_embeds_per_video_id -> num_vids x max_text_per_vid x embed_dim
        # vid_embeds_pooled_per_video_id -> num_vids x embed_dim

        sims = text_embeds_per_video_id @ vid_embeds_pooled_per_video_id.t()

    else:
        # text_embeds_per_video_id -> num_vids x max_text_per_vid x embed_dim
        # vid_embeds_pooled_per_video_id -> num_vids x num_vids x max_text_per_vid x embed_dim
        num_vids, max_text_per_vid, embed_dim = text_embeds_per_video_id.shape

        # num_vids x max_text_per_vid x embed_dim x num_vids
        vid_embeds_pooled_per_video_id = vid_embeds_pooled_per_video_id.permute(1, 2, 3, 0)
        vid_embeds_pooled_per_video_id = vid_embeds_pooled_per_video_id.view(num_vids * max_text_per_vid, embed_dim,
                                                                             num_vids)
        # num_vids x max_text_per_vid x 1 x embed_dim
        text_embeds_per_video_id = text_embeds_per_video_id.unsqueeze(2)
        print("text_embeds_per_video_id", text_embeds_per_video_id.shape)
        text_embeds_per_video_id = text_embeds_per_video_id.view(num_vids * max_text_per_vid, 1, embed_dim)

        sims = torch.bmm(text_embeds_per_video_id, vid_embeds_pooled_per_video_id)
        sims = sims.view(num_vids, max_text_per_vid, 1, num_vids).squeeze(2)
        print("sim==============", sims.shape)

    return sims


def generate_embeds_per_video_id(text_embeds, vid_embeds_pooled, all_vid_ids, pooling_type):
    # Construct dictionary of text embeds per unique video id
    text_embeds_per_video_id = {}

    for idx, v_id in enumerate(all_vid_ids):
        if v_id in text_embeds_per_video_id:
            text_embeds_per_video_id[v_id].append(text_embeds[idx])
        else:
            # 将文本和视频关联 vid
            text_embeds_per_video_id[v_id] = [text_embeds[idx]]

    for v_id in text_embeds_per_video_id:
        text_embeds_per_video_id[v_id] = torch.stack(text_embeds_per_video_id[v_id])

    # num_vids x max_text_per_vid x embed_dim
    text_embeds_per_video_id = pad_and_stack_dict_to_tensor(text_embeds_per_video_id,
                                                            text_embeds_per_video_id.keys(), text_embeds.shape[-1])
    print("text_embeds_per_video_id", text_embeds_per_video_id.shape)
    if pooling_type == 'avg':
        # num_vids x embed_dim
        vid_embeds_pooled_per_video_id = vid_embeds_pooled

    else:
        # Construct dictionary of video embeds for each text per video_id
        vid_embeds_pooled_per_video_id = []
        print("this is vid_embeds_pooled shape", vid_embeds_pooled.shape)
        for i in range(vid_embeds_pooled.shape[0]):
            vid_embeds_pooled_per_video_id.append({})
            for idx, v_id in enumerate(all_vid_ids):
                if v_id in vid_embeds_pooled_per_video_id[i]:
                    vid_embeds_pooled_per_video_id[i][v_id].append(vid_embeds_pooled[i, :, :])
                else:
                    vid_embeds_pooled_per_video_id[i][v_id] = [vid_embeds_pooled[i, :, :]]
                    # print(f"Shape of vid_embeds_pooled_per_video_id[{i}][{v_id}]: {vid_embeds_pooled_per_video_id[i][v_id].shape}")

        print("length====", len(vid_embeds_pooled_per_video_id))
        for i in range(len(vid_embeds_pooled_per_video_id)):
            for v_id in vid_embeds_pooled_per_video_id[i]:
                vid_embeds_pooled_per_video_id[i][v_id] = torch.stack(vid_embeds_pooled_per_video_id[i][v_id])
                # print("======================2222222222222222222222===========================")
                # print(
                #     f"Shape of vid_embeds_pooled_per_video_id[{i}][{v_id}]: {vid_embeds_pooled_per_video_id[i][v_id].shape}")

            # num_vids x max_text_per_vid x embed_dim
            vid_embeds_pooled_per_video_id[i] = pad_and_stack_dict_to_tensor(vid_embeds_pooled_per_video_id[i],
                                                                             vid_embeds_pooled_per_video_id[i].keys(),
                                                                             vid_embeds_pooled.shape[-1])

        # num_vids x num_vids x max_text_per_vid x embed_dim
        vid_embeds_pooled_per_video_id = torch.stack(vid_embeds_pooled_per_video_id)
        # print("last text_embeds_per_video_id",text_embeds_per_video_id.shape)
        # print("last vid_embeds_pooled_per_video_id",vid_embeds_pooled_per_video_id.shape)

    return text_embeds_per_video_id, vid_embeds_pooled_per_video_id


def t2v_metrics(sims):
    # Permute sims so it represents a sequence of text-video similarity matrices.
    # Then obtain the double argsort to position the rank on the diagonal
    sims = sims.unsqueeze(1)
    stacked_sims = sims.permute(1, 0, 2)

    sims_sort = torch.argsort(stacked_sims, dim=-1, descending=True)
    sims_sort_2 = torch.argsort(sims_sort, dim=-1, descending=False)

    ranks = torch.flatten(torch.diagonal(sims_sort_2, dim1=1, dim2=2))

    # Now we need to extract valid ranks, as some belong to inf padding values
    valid_check = torch.flatten(torch.diagonal(sims, dim1=0, dim2=2))
    mask = ~ torch.logical_or(torch.isinf(valid_check), torch.isnan(valid_check))
    valid_ranks = ranks[mask]
    valid_ranks_cpu = valid_ranks.cpu().numpy()

    return compute_metrics(valid_ranks_cpu)


def v2t_metrics(sims):
    # Code to avoid nans
    sims = sims.unsqueeze(1)
    sims[sims != sims] = float('-inf')
    # Forms a similarity matrix
    sims, _ = torch.max(sims, dim=1)
    sims = sims.t()

    sims_sort = torch.argsort(sims, dim=-1, descending=True)
    sims_sort_2 = torch.argsort(sims_sort, dim=-1, descending=False)

    ranks = torch.diag(sims_sort_2).numpy()  # diagonal

    return compute_metrics(ranks)


def compute_metrics(lst):
    metrics = {}
    metrics["R1"] = 100 * float(np.sum(lst == 0)) / len(lst)
    metrics["R5"] = 100 * float(np.sum(lst < 5)) / len(lst)
    metrics["R10"] = 100 * float(np.sum(lst < 10)) / len(lst)
    metrics["R50"] = 100 * float(np.sum(lst < 50)) / len(lst)
    metrics["R100"] = 100 * float(np.sum(lst < 100)) / len(lst)
    metrics["MedR"] = np.median(lst) + 1
    metrics["MeanR"] = np.mean(lst) + 1
    # stats = [metrics[x] for x in ("R1", "R5", "R10")]
    # metrics["geometric_mean_R1-R5-R10"] = scipy.stats.mstats.gmean(stats)
    return metrics


def pad_and_stack_dict_to_tensor(input, order, d=512):
    max_length = max([input[k].shape[0] for k in input])
    padded_input = {k: torch.cat([input[k], torch.full((max_length - input[k].shape[0], d),
                                                       float("-inf"), device=input[k].device)]) for k in input}

    padded_stacked_input = torch.stack([padded_input[k] for k in order], dim=0)
    return padded_stacked_input
