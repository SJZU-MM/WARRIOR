import os
from config.base_config import Config
import numpy as np
import torch
from collections import defaultdict, deque
from trainer.base_trainer import BaseTrainer
from modules.metrics import sim_matrix_training, sim_matrix_inference, generate_embeds_per_video_id
from tqdm import tqdm
import datetime
from modules.dtw_loss import compute_dtw_loss, compute_dtw_alignment_loss
import wandb

# device=torch.device('cuda:6')
class bcolors:
    HEADER = '\033[95m'  # pink
    OKBLUE = '\033[94m'  # blue
    OKGREEN = '\033[92m'  # green
    WARNING = '\033[93m'  # yellow
    FAIL = '\033[91m'  # red
    ENDC = '\033[0m'  # black
    BOLD = '\033[1m'  # black+bold
    UNDERLINE = '\033[4m'  # black+underline


class Trainer(BaseTrainer):
    """
    Trainer class
    Note:
        Inherited from BaseTrainer.
    """

    def __init__(self, model, loss, metrics, optimizer, config: Config, train_data_loader,
                 valid_data_loader, tokenizer, lr_scheduler=None, writer=None):

        super().__init__(model, loss, metrics, optimizer, config, writer)
        self.train_data_loader = train_data_loader
        self.valid_data_loader = valid_data_loader
        self.lr_scheduler = lr_scheduler
        self.tokenizer = tokenizer

        self.pooling_type = config.pooling_type
        self.window_metric = defaultdict(lambda: deque(maxlen=config.eval_window_size))
        # self.best_window = -1.0
        self.best = -1.0
        self.best_5 = -1.0
        self.best_10 = -1.0

    def _train_epoch(self, epoch):
        """
        Training logic for an epoch
        :param epoch: Current training epoch.
        :return: A log that contains all information you want to save.
        """
        dt = datetime.datetime.now()
        print("dt", dt)
        self.model.train()
        total_loss = 0.0
        num_steps = len(self.train_data_loader)
        eval_steps = np.linspace(0, num_steps - 1, self.evals_per_epoch + 1, dtype=int)[1:]

        for batch_idx, data in enumerate(self.train_data_loader):
            # then assume we must tokenize the input, e.g. its a string
            # with torch.autograd.detect_anomaly():
            if self.tokenizer is not None:
                data['text'] = self.tokenizer(data['text'], return_tensors='pt', padding=True,
                                              truncation=True)
            if isinstance(data['text'], torch.Tensor):
                data['text'] = data['text'].to(self.device)
            else:
                data['text'] = {key: val.to(self.device) for key, val in data['text'].items()}

            data['video'] = data['video'].to(self.device)

            txt_aggreated_embed, visual_aggregated_embed = self.model(data)
            video_feature = visual_aggregated_embed
            # video_feature1=video_embeds_pooled['clip']
            sample_num = video_feature.shape[1]
            output = sim_matrix_training(txt_aggreated_embed, video_feature, self.pooling_type)
            loss = self.loss(output, self.model.clip.logit_scale)
            # loss=loss+total_mse_loss
            # similarity_type = 'cosine'
            # softning = 'dtw_prob'
            # gamma_s = 0.1
            # gamma_f = 0.1
            # dtw_loss = compute_dtw_alignment_loss(embs_t=txt_aggreated_embed, embs_v=video_feature,
            #                                       distance_type=similarity_type,
            #                                       softning=softning,
            #                                       gamma_s=gamma_s,
            #                                       gamma_f=gamma_f)

            # loss = loss1 + 0.1* dtw_loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            self.optimizer.zero_grad()

            torch.clamp_(self.model.clip.logit_scale.data, max=np.log(100))

            self.global_step += 1
            if self.writer is not None:
                self.writer.add_scalar('train/loss_train', loss.detach().item(), self.global_step)

            total_loss += loss.detach().item()
            wandb.log({"train_loss": loss})
            # wandb.log({"dtw_loss": dtw_loss})
            wandb.log({"ori": loss})


            # wandb.log({ "train_totalloss": total_loss})

            if batch_idx % self.log_step == 0:
                print('Train Epoch: {} dl: {}/{} Loss: {:.6f}'.format(
                    epoch,
                    batch_idx,
                    num_steps - 1,
                    loss.detach().item()))

            if batch_idx in eval_steps:
                val_res = self._valid_epoch_step(epoch, batch_idx, num_steps - 1)
                self.model.train()
                val_best = val_res['R1']
                if val_best > self.best:
                    self.best = val_best
                    self._save_checkpoint(epoch, save_best=True)

                val_best_5 = val_res['R5']
                if val_best_5 > self.best_5:
                    self.best_5 = val_best_5
                    # self._save_checkpoint(epoch, save_best=True)
                val_best_10 = val_res['R10']
                if val_best_10 > self.best_10:
                    self.best_10 = val_best_10
                    # self._save_checkpoint(epoch, save_best=True)
                print(" Current Best R1 is {}\n\n".format(self.best))
                print(" Current Best R5 is {}\n\n".format(self.best_5))
                print(" Current Best R10 is {}\n\n".format(self.best_10))

                wandb.log({"recall1": val_best, "recall5": val_best_5, "recall10": val_best_10})

        res = {
            'loss_train': total_loss / num_steps
        }

        return res

    def _valid_epoch_step(self, epoch, step, num_steps):
        """
        Validate at a step when training an epoch at a certain step
        :return: A log that contains information about validation
        """
        self.model.eval()
        total_val_loss = 0.0
        text_embed_arr = []
        vid_embed_arr = []

        all_vid_ids = []

        with torch.no_grad():
            for _, data in tqdm(enumerate(self.valid_data_loader)):
                if self.tokenizer is not None:
                    data['text'] = self.tokenizer(data['text'], return_tensors='pt', padding=True, truncation=True)
                if isinstance(data['text'], torch.Tensor):
                    data['text'] = data['text'].to(self.device)
                else:
                    data['text'] = {key: val.to(self.device) for key, val in data['text'].items()}

                data['video'] = data['video'].to(self.device)

                txt_aggreated_embed, visual_aggregated_embed = self.model(data, return_all_frames=True)
                video_feature = visual_aggregated_embed
                text_embed = txt_aggreated_embed
                sample_num2 = video_feature.shape[1]
                text_embed_arr.append(text_embed.cpu())
                vid_embed_arr.append(video_feature.cpu())
                sims_batch = sim_matrix_training(text_embed, video_feature, self.pooling_type)

                curr_loss = self.loss(sims_batch, self.model.clip.logit_scale)
                """
                dwt loss
                """
                # similarity_type = 'cosine'
                # softning = 'dtw_prob'
                # gamma_s = 0.1
                # gamma_f = 0.1
                # dtw_loss = compute_dtw_alignment_loss(embs_t=text_embed, embs_v=video_feature,
                #                                       distance_type=similarity_type,
                #                                       softning=softning,
                #                                       gamma_s=gamma_s,
                #                                       gamma_f=gamma_f)

                # curr_loss = curr_loss + dtw_loss

                """
                dwt loss
                """

                # curr_loss=curr_loss
                total_val_loss += curr_loss.item()
                for v_id in data['video_id']:
                    all_vid_ids.append(v_id)
            # print("视频id all_vid_ids",all_vid_ids)
            text_embeds = torch.cat(text_embed_arr)
            vid_embeds = torch.cat(vid_embed_arr)

            print("cat 后 this is video_feature2", vid_embeds.shape)

            print("cat 后 this is text_embed2", text_embeds.shape)
            # Since we have all pairs, remove duplicate videos when there's multiple captions per video
            vid_embeds_per_video_id = {}
            """
            vid_embeds_per_video_id 的键 (key) 是视频的 ID (v_id)，每个键对应的值 (value) 是对应视频的嵌入向量 (vid_embeds[idx])
            """
            for idx, v_id in enumerate(all_vid_ids):
                if v_id not in vid_embeds_per_video_id:
                    vid_embeds_per_video_id[v_id] = vid_embeds[idx]
            #
            vid_embeds = torch.stack([vid_embeds_per_video_id[v_id] for v_id in vid_embeds_per_video_id])
            print("vid_embeds", vid_embeds.shape)
            print("text_embed", text_embeds.shape)

            sims = sim_matrix_training(text_embeds, vid_embeds, self.pooling_type)

            print("sims", sims.shape)

            # sims = sim_matrix_inference(text_embeds_per_video_id, vid_embeds_pooled_per_video_id, self.pooling_type)

            total_val_loss = total_val_loss / len(self.valid_data_loader)

            metrics = self.metrics
            res = metrics(sims)

            # Compute window metrics
            for m in res:
                self.window_metric[m].append(res[m])

            # Compute average of window metrics
            for m in self.window_metric:
                res[m + "-window"] = np.mean(self.window_metric[m])

            print(f"-----Val Epoch: {epoch}, dl: {step}/{num_steps}-----\n",
                  f"R@1: {res['R1']} (window: {res['R1-window']})\n",
                  f"R@5: {res['R5']} (window: {res['R5-window']})\n",
                  f"R@10: {res['R10']} (window: {res['R10-window']})\n",
                  f"MedR: {res['MedR']} (window: {res['MedR-window']})\n",
                  f"MeanR: {res['MeanR']} (window: {res['MeanR-window']})\n",
                  f"Loss: {total_val_loss}")
            wandb.log({"val_best_1": res['R1'], "val_best_5": res['R5'], "val_best_10": res['R10']
                       })

            res['loss_val'] = total_val_loss
            image_path_file = open(os.path.join(self.checkpoint_dir, 'metrics.txt'), 'a', encoding='utf-8')
            image_path_file.write(str(epoch))
            image_path_file.write(" ")
            image_path_file.write(str(num_steps))
            image_path_file.write(" ")
            image_path_file.write(str(res['R1']))
            image_path_file.write(" ")
            image_path_file.write(str(res['R5']))
            image_path_file.write(" ")
            image_path_file.write(str(res['R10']))
            image_path_file.write(" ")
            image_path_file.write(str(res['MedR']))
            image_path_file.write("\n")
            image_path_file.close()
            if self.writer is not None:
                for m in res:
                    self.writer.add_scalar(f'val/{m}', res[m], self.global_step)

            return res
