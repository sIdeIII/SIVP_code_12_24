import torch
from torch import nn
import torch.nn.functional as F
from gaussian_renderer import renderThuman
from lib.modules.extractor import Unet
from lib.modules.gs_regresser import GSRegresser
from lib.modules.projector import Projector
from lib.modules.rvhgs import (
    FUSE_POINT_CHUNK, GeometryAppearanceFusion, GeometryAppearanceResidualHead,
    RayConstrainedDepthCorrection, Stage2OcclusionAwareMVF,
    ViewConfidenceNet, camera_centres, run_with_checkpoint_if_needed,
    residual_deltas_attr, residual_deltas_xyz)
from lib.network_1 import HumanModel as Stage1Model
import lib.utils as utils


class HumanModel(nn.Module):
    VIS_MARGIN, VIS_TEMP = 0.04, 0.01
    OPACITY_FLOOR, SCALE_MIN = 0.02, 0.001

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        stage1_cfg = cfg.clone()
        stage1_cfg.defrost()
        stage1_cfg.ray.num_hyp = int(cfg.stage1_ray.num_hyp)
        stage1_cfg.ray.max_offset = float(cfg.stage1_ray.max_offset)
        self.net1 = Stage1Model(stage1_cfg)

        self.gs_regresser = GSRegresser(
            in_ch=64, hidden_dim=256, in_rgb=True, require_opacity=True,
            opacity_acti="sigmoid", require_rgb=True)
        self.projector = Projector()
        self.ref_view_num = cfg.dataset.valid_ref_view_num
        self.img_encoder = Unet(
            3, encoder_dim=self.cfg.model.encoder.gsnet.encoder_dims,
            decoder_dim=self.cfg.model.encoder.gsnet.decoder_dims)
        self.depth_refiner = Unet(
            4, encoder_dim=self.cfg.model.encoder.gsnet.encoder_dims,
            decoder_dim=self.cfg.model.encoder.gsnet.decoder_dims, predict_depth=True)

        self.MVF = Stage2OcclusionAwareMVF(in_ch=64)
        self.view_confidence = ViewConfidenceNet(feature_dim=64)
        self.geometry_appearance_fusion = GeometryAppearanceFusion(feature_dim=64)
        self.residual_head = GeometryAppearanceResidualHead(
            point_feature_dim=64, pixel_feature_dim=64, max_xyz_offset=0.025, max_log_scale=0.15)
        self.ray_depth_correction = RayConstrainedDepthCorrection(
            num_hyp=int(cfg.ray.num_hyp), max_offset=float(cfg.ray.max_offset),
            init_temp=0.05, min_views=2)
        self.use_residual = bool(cfg.ablation.use_residual)
        self.use_ray = bool(cfg.ablation.use_ray)
        self.use_occlusion = bool(cfg.ablation.use_occlusion)
        self.MVF.use_occlusion = self.use_occlusion
        self.fusion_step_idx = 0

    def render_gaussians(self, data, index, xyz, rot, scale, opacity, rgb):
        rendered = renderThuman(
            data, index, xyz, rgb, rot, scale, opacity, bg_color=self.cfg.dataset.bg_color)
        return rendered[0].unsqueeze(0), rendered[1].unsqueeze(0), rendered[2].unsqueeze(0)

    def compute_visibility(self, points, extr, intr, height, width, zbuffer):
        if not self.use_occlusion:
            zbuf, depth = self.projector.project_to_depth(points, extr, intr, height, width, zbuffer)
            zbuf = zbuf.reshape(*depth.shape[:2], *zbuf.shape[-2:])
            visibility = (1 - torch.abs(zbuf - depth) / (zbuf + 1e-9)).clamp(0, 1)
            return visibility.float()
        _, nuv, depth = self.projector.project(points, extr, intr, height, width)
        grid = nuv.reshape(-1, 1, nuv.shape[-2], 2)
        zbuf = F.grid_sample(zbuffer.float(), grid.float(), mode="nearest", align_corners=False)
        zbuf = zbuf[:, 0, 0].reshape(depth.shape).unsqueeze(-1)
        depth = depth.unsqueeze(-1)
        in_bounds = ((nuv.abs() <= 1.0).all(dim=-1, keepdim=True) & (depth > 1e-4)).float()
        visibility = torch.sigmoid((float(self.VIS_MARGIN) - (depth - zbuf)) / float(self.VIS_TEMP))
        visibility = torch.where(zbuf > 1e-4, visibility, torch.ones_like(visibility)) * in_bounds
        return visibility

    def fuse_multiview_in_chunks(self, points, visibility, keep_per_view, fuse_one_chunk, slice_chunk_inputs):
        self.fusion_step_idx += 1
        if keep_per_view is None:
            keep_per_view = self.use_residual and self.fusion_step_idx <= 2

        point_count = points.shape[1]
        view_count = visibility.shape[1]
        fused_parts, rgb_parts, feat_parts, rgb_sample_parts = [], [], [], []
        for start in range(0, point_count, int(FUSE_POINT_CHUNK)):
            end = min(point_count, start + int(FUSE_POINT_CHUNK))
            feat, rgb, feat_sampled, rgb_sampled = run_with_checkpoint_if_needed(
                fuse_one_chunk, slice_chunk_inputs(start, end))
            fused_parts.append(feat)
            rgb_parts.append(rgb)
            if keep_per_view:
                feat_parts.append(feat_sampled)
                rgb_sample_parts.append(rgb_sampled)

        feat = torch.cat(fused_parts, dim=1)
        rgb = torch.cat(rgb_parts, dim=1)
        if keep_per_view:
            per_view = torch.cat(feat_parts, dim=2)
            rgb_per_view = torch.cat(rgb_sample_parts, dim=2)
        else:
            per_view = feat.new_zeros(1, view_count, 0, feat.shape[-1])
            rgb_per_view = None
        return feat, rgb, per_view, rgb_per_view

    def multi_view_fusion(self, points, extr, intr, height, width, feat_map, image,
                          visibility, keep_per_view=None):
        def fuse_one_chunk(points_chunk, vis_chunk, feat_map, image):
            feat_sampled, rgb_sampled = self.projector.sample_projected(
                points_chunk, extr, intr, height, width, feat_map, image)
            if image is not None:
                rgb_sampled = rgb_sampled.reshape(*vis_chunk.shape[:2], *rgb_sampled.shape[-2:])
            feat_sampled = feat_sampled.reshape(*vis_chunk.shape[:2], *feat_sampled.shape[-2:])
            feat, attention = self.MVF(feat_sampled, vis_chunk)
            rgb = None
            if image is not None:
                rgb = torch.sum(attention * rgb_sampled, dim=1)
            return feat, rgb, feat_sampled, rgb_sampled

        def slice_chunk_inputs(start, end):
            return (points[:, start:end], visibility[:, :, start:end], feat_map, image)

        return self.fuse_multiview_in_chunks(
            points, visibility, keep_per_view, fuse_one_chunk, slice_chunk_inputs)

    def normalize_depth(self, depth, near, far):
        depth = (depth - near[..., None, None]) / (far - near)[..., None, None]
        return depth * 2 - 1

    def unnormalize_depth(self, depth, near, far):
        depth = 0.5 * depth + 0.5
        return depth * (far - near)[..., None, None] + near[..., None, None]

    def get_near_far(self, depth, depth_mask):
        near, far = [], []
        for index in range(depth.shape[0]):
            selected = depth[index][depth_mask[index]]
            if selected.numel() == 0:
                selected = depth[index]
            near_i = selected.min()
            far_i = selected.max()
            far_i = far_i + ((far_i - near_i) * 0.1)
            near.append(near_i)
            far.append(far_i)
            depth[index][~depth_mask[index]] = far_i
        near = torch.stack(near, dim=0)
        far = torch.stack(far, dim=0)
        near = near - ((far - near) * 0.02)
        return near, far

    def predict_gaussians(self, data, render=False):
        batch_size = data["ref"]["image"].shape[0]
        _, _, height, width = data["ref"]["image"].shape[1:]
        image = data["ref"]["image"].reshape(-1, data["ref"]["image"].shape[2], height, width)
        mask = data["ref"]["mask"].to(torch.bool)
        extr = data["ref"]["extr"]
        intr = data["ref"]["intr"]
        with torch.no_grad():
            imgs, depth_mask, depth, encoder_feat, decoder_feat, coarse_pcd, coarse_rgb_feat, coarse_pcd_feat = self.net1.render_ref_view(data)
            del imgs, encoder_feat, decoder_feat, coarse_pcd, coarse_rgb_feat, coarse_pcd_feat


        depth_mask = depth_mask > 0.95
        depth = depth.flatten(0, 1)
        depth_height, depth_width = depth.shape[-2:]
        depth = depth.reshape(*depth.shape[:2], -1)
        depth_mask = depth_mask.reshape(*depth.shape[:2], -1)
        near, far = self.get_near_far(depth, depth_mask)
        depth = self.normalize_depth(depth, near, far)
        depth = depth.reshape(*depth.shape[:2], depth_height, depth_width)
        depth_mask = depth_mask.reshape(batch_size * self.ref_view_num, 1, height, width)
        refined_depth, depth_encoder_feat, depth_decoder_feat = self.depth_refiner(image, depth)
        del depth_encoder_feat

        depth_loss = None
        if refined_depth.requires_grad:
            depth_mask = depth_mask.reshape(*depth_mask.shape[:2], height, width)
            valid_mask = depth_mask & mask.flatten(0, 1)
            refine_loss = (depth[valid_mask].detach() - refined_depth[valid_mask]).abs().mean()
            depth_loss = (refine_loss, refined_depth.clone(), image)
            if not render:
                return depth_loss

        depth = depth.reshape(*depth.shape[:2], -1)
        refined_depth = refined_depth.reshape(*depth.shape[:2], -1)
        depth = self.unnormalize_depth(depth, near, far)
        refined_depth = self.unnormalize_depth(refined_depth, near, far)
        depth = depth.reshape(batch_size, self.ref_view_num, 1, height, width)
        refined_depth = refined_depth.reshape(-1, 1, height, width)
        refined_depth[~mask[0]] = 0

        if render:
            _, _, decoder_feat = self.img_encoder(image, None)
            xyz = utils.depth2pc(refined_depth, extr.flatten(0, 1), intr.flatten(0, 1))
            xyz = xyz.reshape(batch_size, self.ref_view_num, height, width, -1)
            decoder_feat = decoder_feat.reshape(batch_size, self.ref_view_num, *decoder_feat.shape[1:])
            depth_decoder_feat = depth_decoder_feat.reshape(
                batch_size, self.ref_view_num, *depth_decoder_feat.shape[1:])
            image = image.reshape(batch_size, self.ref_view_num, *image.shape[1:])

            self.fusion_step_idx = 0
            extrinsics, intrinsics = extr[0], intr[0]
            point_mask = mask[0].permute(0, 2, 3, 1).squeeze(-1)
            xyz = xyz[0][point_mask][None]
            source_view = torch.arange(self.ref_view_num, device=xyz.device)[:, None, None].expand(
                -1, height, width)[point_mask]
            decoder_feat = decoder_feat[0]
            depth_decoder_feat = depth_decoder_feat[0]
            image = image[0]

            refined_depth = refined_depth.detach()
            feat_map = torch.cat([decoder_feat, depth_decoder_feat], dim=1)
            del depth_decoder_feat

            visibility = self.compute_visibility(xyz, extrinsics, intrinsics, height, width, refined_depth)
            if self.use_ray:
                xyz = self.ray_depth_correction(
                    xyz, decoder_feat, extrinsics.float(), intrinsics.float(),
                    camera_centres(extrinsics.float())[source_view], visibility,
                    self.projector, height, width)
            if self.use_residual:
                if self.use_ray:
                    visibility = self.compute_visibility(
                        xyz, extrinsics, intrinsics, height, width, refined_depth)
                rgb_feat, _, per_view_feat, _ = self.multi_view_fusion(
                    xyz, extrinsics, intrinsics, height, width, feat_map, image,
                    visibility, keep_per_view=True)
                xyz = self.geometry_residual(per_view_feat, rgb_feat, visibility, xyz)
                del rgb_feat, per_view_feat

            visibility = self.compute_visibility(xyz, extrinsics, intrinsics, height, width, refined_depth)
            attr_feat, attr_rgb, attr_per_view, _ = self.multi_view_fusion(
                xyz, extrinsics, intrinsics, height, width, feat_map, image,
                visibility, keep_per_view=True)
            rot, scale, opacity, rgb = self.gs_regresser(attr_feat, attr_rgb)
            if self.use_residual:
                rot, scale, opacity, rgb = self.appearance_residual(
                    attr_per_view, attr_feat, visibility, rot, scale, opacity, rgb)
            return (*self.apply_attribute_floor(xyz, rot, scale, opacity, rgb), depth_loss)
        return depth_loss

    def forward(self, data, render=False):
        if not render:
            return self.predict_gaussians(data, render)
        xyz, rot, scale, opacity, rgb, depth_loss = self.predict_gaussians(data, render)
        img_pred, depth_pred, alpha_pred = self.render_gaussians(
            data, 0, xyz[0], rot[0], scale[0], opacity[0], rgb[0])
        return img_pred, alpha_pred, depth_loss

    def train(self, mode=True):
        super().train(mode)
        self.net1.eval()
        return self

    def geometry_residual(self, per_view_feat, fused_feat, visibility, xyz):
        feature = F.layer_norm(per_view_feat, (per_view_feat.shape[-1],))
        point_feature = F.layer_norm(fused_feat, (fused_feat.shape[-1],))
        delta_xyz = residual_deltas_xyz(
            self.view_confidence, self.geometry_appearance_fusion, self.residual_head,
            feature, point_feature, visibility)
        return xyz + delta_xyz

    def appearance_residual(self, per_view_feat, fused_feat, visibility, rot, scale, opacity, rgb):
        visibility = torch.nan_to_num(visibility, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        feature = F.layer_norm(per_view_feat, (per_view_feat.shape[-1],))
        point_feature = F.layer_norm(fused_feat, (fused_feat.shape[-1],))
        delta = residual_deltas_attr(
            self.view_confidence, self.geometry_appearance_fusion, self.residual_head,
            feature, point_feature, visibility)
        rot = F.normalize(rot + delta["rot"], dim=-1)
        scale = scale * torch.exp(delta["log_scale"][..., :scale.shape[-1]])
        opacity = torch.sigmoid(torch.logit(opacity.clamp(1e-4, 1 - 1e-4)) + delta["opacity"])
        rgb = (rgb + delta["rgb"] * torch.exp(-delta["uncertainty"])).clamp(0, 1)
        return rot, scale, opacity, rgb

    def apply_attribute_floor(self, xyz, rot, scale, opacity, rgb):
        return (xyz, rot, scale + self.SCALE_MIN,
                self.OPACITY_FLOOR + (1.0 - self.OPACITY_FLOOR) * opacity, rgb)
