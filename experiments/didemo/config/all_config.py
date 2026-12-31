import os
import argparse
from config.base_config import Config



class AllConfig(Config):
    def __init__(self):
        super().__init__()

    def parse_args(self):
        description = 'Text-to-Video Retrieval'
        parser = argparse.ArgumentParser(description=description)

        # data parameters
        parser.add_argument('--dataset_name', type=str, default='DiDeMo', help="Dataset name")
        parser.add_argument('--videos_dir', type=str, default='data/didemo/videos',
                            help="Location of videos")
        parser.add_argument('--msrvtt_train_file', type=str, default='9k')
        parser.add_argument('--num_frames', type=int, default=64)
        parser.add_argument('--video_sample_type', default='uniform', help="'rand'/'uniform'")
        parser.add_argument('--input_res', type=int, default=224)

        # experiment parameters
        parser.add_argument('--exp_name', type=str, required=True, help="Name of the current experiment")
        parser.add_argument('--output_dir', type=str, default='outputs')
        parser.add_argument('--save_every', type=int, default=1, help="Save model every n epochs")
        parser.add_argument('--log_step', type=int, default=10, help="Print training log every n steps")
        parser.add_argument('--evals_per_epoch', type=int, default=30, help="Number of times to evaluate per epoch")
        parser.add_argument('--load_epoch', type=int,help="Epoch to load from exp_name, or -1 to load model_best.pth")
        parser.add_argument('--eval_window_size', type=int, default=5, help="Size of window to average metrics")
        parser.add_argument('--metric', type=str, default='t2v', help="'t2v'/'v2t'")
        #parser.add_argument('--metric', type=str, default='v2t', help="'t2v'/'v2t'")


        # model parameters
        parser.add_argument('--huggingface', action='store_true', default=False)
        parser.add_argument('--arch', type=str, default='clip_transformer')
        parser.add_argument('--clip_arch', type=str, default='ViT-B/32',
                            help="CLIP arch. only when not using huggingface")
        parser.add_argument('--embed_dim', type=int, default=512, help="Dimensionality of the model embedding")

        # training parameters
        parser.add_argument('--loss', type=str, default='clip')
        parser.add_argument('--clip_lr', type=float, default=7e-7, help='Learning rate used for CLIP params')
        parser.add_argument('--noclip_lr', type=float, default=1e-5, help='Learning rate used for new params')
        parser.add_argument('--batch_size', type=int, default=10)
        parser.add_argument('--num_epochs', type=int, default=30)
        parser.add_argument('--weight_decay', type=float, default=0.2, help='Weight decay')
        parser.add_argument('--warmup_proportion', type=float, default=0.1,
                            help='Warmup proportion for learning rate schedule')

        # frame pooling parameters
        parser.add_argument('--pooling_type', type=str)
        parser.add_argument('--k', type=int, default=-1, help='K value for topk pooling')
        parser.add_argument('--attention_temperature', type=float, default=0.01,
                            help='Temperature for softmax (used in attention pooling only)')
        parser.add_argument('--num_mha_heads', type=int, default=1,
                            help='Number of parallel heads in multi-headed attention')
        parser.add_argument('--transformer_dropout', type=float, default=0.3,
                            help='Dropout prob. in the transformer pooling')

        # system parameters
        parser.add_argument('--num_workers', type=int, default=8)
        parser.add_argument('--seed', type=int, default=42, help='Random seed')
        parser.add_argument('--no_tensorboard', action='store_true', default=False)
        parser.add_argument('--tb_log_dir', type=str, default='outputs/logs')
        # 添加！！！！！！！！！！！！！！！！！！
        # parser.add_argument("--local_rank", type=int)
        """
        PCME
        """
        parser.add_argument('--criterion_name', type=str, default='pcme')
        parser.add_argument('--init_negative_scale', type=int, default=15, help='init_negative_scale ')
        parser.add_argument('--init_shift', type=int, default=15, help='init_shift')
        parser.add_argument('--num_samples', type=int, default=7, help='num_samples')
        parser.add_argument('--vib_beta', type=float, default=0.00001, help='vib_beta')
        parser.add_argument('--criterion__negative_sampling_ratio', type=int, default=-1,
                            help='criterion__negative_sampling_ratio')
        # uniform_lambda
        parser.add_argument('--uniform_lambda', type=int, default=0, help='uniform_lambda')
        parser.add_argument('--num_query_tokens', type=int, default=10, help='num_query_tokens')
        # hidden_size
        parser.add_argument('--hidden_size', type=int, default=512, help='hidden_size')
        # layer_norm_eps
        parser.add_argument('--layer_norm_eps', type=float, default=1e-12, help='hidden_size')
        # num_hidden_layers
        parser.add_argument('--num_qformer_layers', type=int, default=8, help='num_hidden_layers')
        parser.add_argument('--qfomer_num_head', type=int, default=8, help='qfomer_num_head')
        # attention_probs_dropout_prob
        parser.add_argument('--attention_probs_dropout_prob', type=float, default=0.1, help='attention_probs_dropout_prob')

        # emattn
        parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
                            help="Type of positional embedding to use on top of the image features")
        parser.add_argument("--max_q_l", type=int, default=32)
        parser.add_argument('--hidden_dim', default=512, type=int,
                            help="Size of the embeddings (dimension of the transformer)")
        parser.add_argument('--input_dropout', default=0.5, type=float,
                            help="Dropout applied in input")
        parser.add_argument("--use_txt_pos", action="store_true", help="use position_embedding for text as well.")
        parser.add_argument('--dropout', default=0.1, type=float,
                            help="Dropout applied in the transformer")

        parser.add_argument('--nheads', default=8, type=int,
                            help="Number of attention heads inside the transformer's attentions")
        parser.add_argument('--dim_feedforward', default=1024, type=int,
                            help="Intermediate size of the feedforward layers in the transformer blocks")
        parser.add_argument('--enc_layers', default=4, type=int,
                            help="Number of encoding layers in the transformer")
        parser.add_argument('--dec_layers', default=2, type=int,
                            help="Number of decoding layers in the transformer")
        parser.add_argument('--pre_norm', action='store_true')
        parser.add_argument('--em_iter', default=5, type=int)
        parser.add_argument('--n_txt_mu', default=9, type=int)

        parser.add_argument('--n_visual_mu', default=12, type=int)
        parser.add_argument('--cross_fusion',default=False)

        parser.add_argument('--n_head', default=4, type=int)
        parser.add_argument('--n_layer', default=8, type=int)






        args = parser.parse_args()

        args.model_path = os.path.join(args.output_dir, args.exp_name)
        args.tb_log_dir = os.path.join(args.tb_log_dir, args.exp_name)

        return args
