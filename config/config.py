from yacs.config import CfgNode as CN


class Config:
    def __init__(self):
        self.cfg = CN()
        self.cfg.name = ''
        self.cfg.stage1_ckpt = None
        self.cfg.restore_ckpt = None
        self.cfg.depth_ckpt = None
        self.cfg.lr = 0.0
        self.cfg.wdecay = 0.0
        self.cfg.batch_size = 0
        self.cfg.stage_1_num_steps = 0
        self.cfg.depth_refine_num_steps = 0
        self.cfg.stage_2_num_steps = 0

        self.cfg.ablation = CN()
        self.cfg.ablation.use_occlusion = True
        self.cfg.ablation.use_ray = True
        self.cfg.ablation.use_residual = True
        self.cfg.ray = CN()
        self.cfg.ray.num_hyp = 6
        self.cfg.ray.max_offset = 0.01
        self.cfg.stage1_ray = CN()
        self.cfg.stage1_ray.num_hyp = 6
        self.cfg.stage1_ray.max_offset = 0.01

        self.cfg.dataset = CN()
        self.cfg.dataset.source_id = None
        self.cfg.dataset.train_novel_id = None
        self.cfg.dataset.val_novel_id = None
        self.cfg.dataset.use_hr_img = None
        self.cfg.dataset.data_root = ''
        self.cfg.dataset.training_view_num = 0
        self.cfg.dataset.ref_view = []
        self.cfg.dataset.ref_view_num = 4
        self.cfg.dataset.valid_ref_view_num = 4
        self.cfg.dataset.ratio = 1.0
        self.cfg.dataset.loader = 'renderpeople'
        self.cfg.dataset.slice_extrinsics = False
        self.cfg.dataset.bg_color = [0, 0, 0]
        self.cfg.dataset.zfar = 1000.0
        self.cfg.dataset.znear = 0.1
        self.cfg.dataset.trans = [0.0, 0.0, 0.0]
        self.cfg.dataset.scale = 1.0

        self.cfg.record = CN()
        self.cfg.record.ckpt_path = None
        self.cfg.record.show_path = None
        self.cfg.record.logs_path = None
        self.cfg.record.file_path = None
        self.cfg.record.loss_freq = 0
        self.cfg.record.eval_freq = 0

        self.cfg.model = CN()
        self.cfg.model.encoder = CN()
        self.cfg.model.encoder.gsnet = CN()
        self.cfg.model.encoder.gsnet.encoder_dims = None
        self.cfg.model.encoder.gsnet.decoder_dims = None

    def get_cfg(self):
        return self.cfg.clone()

    def load(self, config_file):
        self.cfg.defrost()
        self.cfg.merge_from_file(config_file)
        self.cfg.freeze()
