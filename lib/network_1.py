import torch
from torch import nn

from gaussian_renderer import renderThuman, renderThuman_R
from lib.SnowflakeNet.model_pu import ModelPU
from lib.modules.extractor import Unet
from lib.modules.gs_regresser import GSRegresser
from lib.modules.mvf import MVF
from lib.modules.rvhgs import (
    RasterAlignedProjector, RayConstrainedDepthCorrection, SMPLZBuffer,
    Stage1OcclusionAwareMVF, VisibilityUpdateHead, alpha_normalized_depth,
    apply_visibility_update, best_view_camera_centres, blend_occlusion_depth,
    camera_centres, fuse_stage1_in_chunks, occlusion_visibility, render_reference_views)


def to_cuda(data):
    for key in data:
        if key in ["scale", "transl", "y_transl", "human_height", "v_scale", "Rh", "Th"]:
            if isinstance(data[key], torch.Tensor):
                data[key] = data[key].cuda()
            else:
                data[key] = torch.tensor(data[key]).cuda()
    return data


class HumanModel(nn.Module):
    VIS_MARGIN, VIS_TEMP = 0.04, 0.01
    OCC_ALPHA_LO, OCC_ALPHA_HI = 0.3, 0.7

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ref_view_num = cfg.dataset.valid_ref_view_num
        self.img_encoder = Unet(encoder_dim=self.cfg.model.encoder.gsnet.encoder_dims,
                                decoder_dim=self.cfg.model.encoder.gsnet.decoder_dims)
        self.depth_refiner = Unet(4, rgb_dim=3, encoder_dim=self.cfg.model.encoder.gsnet.encoder_dims,
                                  decoder_dim=self.cfg.model.encoder.gsnet.decoder_dims, predict_depth=True)
        self.MVF = Stage1OcclusionAwareMVF(in_ch=32)
        self.gs_regresser = GSRegresser(in_ch=160, in_rgb=True)
        self.PU = ModelPU(up_factors=[1, 4], in_rgb=True, dim_feat=32,
                          rgb_dim=cfg.dataset.valid_ref_view_num, use_global_feat=True)
        self.projector = RasterAlignedProjector()
        self.smpl_zbuffer = SMPLZBuffer()
        self.ray_depth_correction = RayConstrainedDepthCorrection(
            num_hyp=int(cfg.ray.num_hyp), max_offset=float(cfg.ray.max_offset),
            init_temp=0.05, min_views=1.5)
        self.visibility_update = VisibilityUpdateHead(
            point_dim=128, feat_dim=32, max_xyz=0.03, max_log_scale=0.15, max_rgb=0.25)
        self.occ_depth = None
        self.use_occlusion = bool(cfg.ablation.use_occlusion)
        self.use_ray = bool(cfg.ablation.use_ray)

    def render_ref_view(self, data):
        xyz, rot, scale, opacity, rgb, encoder_feat, decoder_feat, rgb_feat, pcd_feat, _ = self.predict_gaussians(data)
        batch_size = xyz.shape[0]
        img_list, depth_list, mask_list = [], [], []
        views = data["ref"]["image"].shape[1]
        for batch_index in range(batch_size):
            for view in range(views):
                rendered = renderThuman_R(
                    data, batch_index, view, xyz[batch_index], rgb[batch_index], rot[batch_index],
                    scale[batch_index], opacity[batch_index], bg_color=self.cfg.dataset.bg_color)
                img_list.append(rendered[0].unsqueeze(0))
                depth_list.append(rendered[1].unsqueeze(0))
                mask_list.append(rendered[2].unsqueeze(0))
        img_pred = torch.concat(img_list, dim=0).reshape(batch_size, views, *img_list[0].shape[1:])
        depth_pred = torch.concat(depth_list, dim=0).reshape(batch_size, views, *depth_list[0].shape[1:])
        mask_pred = torch.concat(mask_list, dim=0).reshape(batch_size, views, *mask_list[0].shape[1:])
        return img_pred, mask_pred, depth_pred, encoder_feat, decoder_feat, xyz, rgb_feat, pcd_feat

    def render_gaussians(self, data, xyz, rot, scale, opacity, rgb):
        batch_size = xyz.shape[0]
        img_list, depth_list, mask_list = [], [], []
        for batch_index in range(batch_size):
            rendered = renderThuman(
                data, batch_index, xyz[batch_index], rgb[batch_index], rot[batch_index],
                scale[batch_index], opacity[batch_index], bg_color=self.cfg.dataset.bg_color)
            img_list.append(rendered[0].unsqueeze(0))
            depth_list.append(rendered[1].unsqueeze(0))
            mask_list.append(rendered[2].unsqueeze(0))
        return torch.concat(img_list, dim=0), torch.concat(mask_list, dim=0), torch.concat(depth_list, dim=0)

    def compute_visibility(self, points, extr, intr, height, width, zbuffer):
        if not self.use_occlusion:
            zbuf, depth = self.projector.project_to_depth(points, extr, intr, height, width, zbuffer)
            zbuf = zbuf.reshape(*depth.shape[:2], *zbuf.shape[-2:])
            visibility = (1 - torch.abs(zbuf - depth) / (zbuf + 1e-9)).clamp(0, 1)
            return visibility.float()
        return occlusion_visibility(
            self.projector, points, extr, intr, height, width, zbuffer, self.VIS_MARGIN, self.VIS_TEMP)

    def multi_view_fusion(self, points, extr, intr, height, width, feat_map, image, visibility):
        return fuse_stage1_in_chunks(
            self.projector, self.MVF, points, extr, intr, height, width, feat_map, image,
            visibility, self.use_occlusion, MVF.forward)

    def world2smpl(self, xyz, param):
        return torch.matmul(xyz - param["Th"], param["Rh"])

    def smpl2world(self, xyz, param):
        return torch.matmul(xyz, param["Rh"].transpose(1, 2)) + param["Th"]

    def predict_gaussians(self, data):
        data["target"] = to_cuda(data["target"])
        _, _, height, width = data["ref"]["image"].shape[1:]
        image = data["ref"]["image"].reshape(-1, data["ref"]["image"].shape[2], height, width)
        if isinstance(data["target"]["smpl"], torch.Tensor):
            smpl = data["target"]["smpl"].cuda()
        else:
            smpl = torch.from_numpy(data["target"]["smpl"])[None].cuda()
        extr, intr = data["ref"]["extr"][0], data["ref"]["intr"][0]
        smpl_depth = self.smpl_zbuffer(smpl, data["ref"]["extr"], data["ref"]["intr"], height, width)
        visibility = self.compute_visibility(smpl, extr, intr, height, width, smpl_depth)

        _, encoder_feat, decoder_feat = self.img_encoder(image, None)
        rgb_feat, _ = self.multi_view_fusion(
            smpl, extr, intr, height, width, encoder_feat, None, visibility)
        pcd = self.world2smpl(smpl, data["target"])
        pcd, pcd_feat, _ = self.PU(pcd, rgb_feat.permute(0, 2, 1), visibility.squeeze(-1))
        pcd = self.smpl2world(pcd, data["target"])

        visibility = self.compute_visibility(pcd, extr, intr, height, width, smpl_depth)
        rgb_feat, rgb = self.multi_view_fusion(
            pcd, extr, intr, height, width, decoder_feat, image, visibility)
        local_feat = torch.cat([rgb_feat, pcd_feat], dim=-1)
        rot, scale, opacity, rgb = self.gs_regresser(local_feat, rgb)

        if self.use_ray:
            ray_origins = best_view_camera_centres(pcd, camera_centres(extr.float()), visibility)
            pcd = self.ray_depth_correction(
                pcd, decoder_feat, extr.float(), intr.float(), ray_origins,
                visibility, self.projector, height, width)
            with torch.no_grad():
                _, render_depth, render_alpha = render_reference_views(
                    data, pcd, rot, scale, opacity, rgb, self.cfg.dataset.bg_color)
            self.occ_depth = blend_occlusion_depth(
                alpha_normalized_depth(render_depth, render_alpha),
                render_alpha, smpl_depth, self.OCC_ALPHA_LO, self.OCC_ALPHA_HI)
            new_visibility = self.compute_visibility(
                pcd, extr, intr, height, width, self.occ_depth)
            new_rgb_feat, new_rgb = self.multi_view_fusion(
                pcd, extr, intr, height, width, decoder_feat, image, new_visibility)
            delta = self.visibility_update(
                pcd_feat, rgb_feat, new_rgb_feat, rgb, new_rgb, visibility, new_visibility)
            pcd, scale, opacity, rgb = apply_visibility_update(pcd, scale, opacity, rgb, delta)
        else:
            self.occ_depth = None
            new_rgb_feat = rgb_feat
        return pcd, rot, scale, opacity, rgb, encoder_feat, decoder_feat, new_rgb_feat, pcd_feat, None

    def forward(self, data, render=True):
        if not render:
            return self.predict_gaussians(data)
        pcd, rot, scale, opacity, rgb = self.predict_gaussians(data)[:5]
        img_pred, mask_pred, depth_pred = self.render_gaussians(data, pcd, rot, scale, opacity, rgb)
        return img_pred, mask_pred, depth_pred, None
