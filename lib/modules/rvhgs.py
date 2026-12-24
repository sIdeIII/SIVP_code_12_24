from __future__ import annotations

import math
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from gaussian_renderer import renderThuman_R
from lib.modules.mvf import MVF
from lib.modules.projector import Projector

SMPL_FACE_PATHS = (
    "/workspace/lty/GaussianAvatar/assets/smpl_files/smpl/SMPL_NEUTRAL.pkl",
    "/workspace/lty/RoGSplat/assets/smpl_files/smpl/SMPL_NEUTRAL.pkl",
)

FUSE_POINT_CHUNK = 8192


def run_with_checkpoint_if_needed(fn, args):
    need = torch.is_grad_enabled() and any(
        t.requires_grad for t in args if torch.is_tensor(t))
    if need:
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


class RasterAlignedProjector(Projector):
    def uv_normalize(self, uv, h, w):
        scale = torch.tensor([float(w), float(h)], device=uv.device,
                             dtype=uv.dtype)[None, None, None, :]
        return 2.0 * uv / scale - 1.0

    def sample_projected(self, pts, extrinsic, intrinsic, h, w, img_feat=None, img=None):
        _, nuv, _ = self.project(pts, extrinsic, intrinsic, h, w)
        nuv = nuv.view(-1, 1, *nuv.shape[-2:])
        rgb_sampled = feat_sampled = None
        if img is not None:
            rgb_sampled = F.grid_sample(img, nuv, align_corners=False)[:, :, 0].permute(0, 2, 1)
        if img_feat is not None:
            feat_sampled = F.grid_sample(img_feat, nuv, align_corners=False).squeeze(2).permute(0, 2, 1)
        return feat_sampled, rgb_sampled


class SMPLZBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        path = next(p for p in SMPL_FACE_PATHS if os.path.exists(p))
        with open(path, "rb") as handle:
            faces = np.asarray(pickle.load(handle, encoding="latin1")["f"], dtype=np.int64)
        self.register_buffer("faces", torch.from_numpy(faces), persistent=False)

    @torch.no_grad()
    def forward(self, verts, extr, intr, H, W):
        from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
        from pytorch3d.renderer.camera_conversions import _cameras_from_opencv_projection
        from pytorch3d.structures import Meshes
        B, V = extr.shape[:2]
        e = extr.reshape(B * V, 3, 4).float()
        k = intr.reshape(B * V, 3, 3).float()
        mesh_verts = verts.float().unsqueeze(1).expand(B, V, -1, -1).reshape(B * V, -1, 3).contiguous()
        mesh_faces = self.faces.to(verts.device).unsqueeze(0).expand(B * V, -1, -1).contiguous()
        size = torch.tensor([[H, W]], device=verts.device, dtype=torch.float32).expand(B * V, -1)
        cameras = _cameras_from_opencv_projection(e[:, :, :3], e[:, :, 3], k, size)
        rasterizer = MeshRasterizer(cameras=cameras, raster_settings=RasterizationSettings(
            image_size=(int(H), int(W)), blur_radius=0.0, faces_per_pixel=1,
            bin_size=None, max_faces_per_bin=20000, perspective_correct=False))
        z = rasterizer(Meshes(verts=mesh_verts, faces=mesh_faces)).zbuf[..., 0]
        return torch.where(z > 0, z, torch.zeros_like(z)).unsqueeze(1)


def visibility_from_depth_gap(point_z, occ_z, margin, temp):
    vis = torch.sigmoid((float(margin) - (point_z - occ_z)) / float(temp))
    return torch.where(occ_z > 1e-4, vis, torch.ones_like(vis))


@torch.no_grad()
def occlusion_visibility(projector, points, extr, intr, H, W, occ_depth, margin=0.04, temp=0.01):
    _, nuv, z = projector.project(points, extr, intr, H, W)
    grid = nuv.reshape(-1, 1, nuv.shape[-2], 2)
    depth = F.grid_sample(occ_depth.float(), grid.float(), mode="nearest", align_corners=False)
    depth = depth[:, 0, 0].reshape(z.shape).unsqueeze(-1)
    z = z.unsqueeze(-1)
    in_bounds = ((nuv.abs() <= 1.0).all(dim=-1, keepdim=True) & (z > 1e-4)).float()
    visibility = visibility_from_depth_gap(z, depth, margin, temp) * in_bounds
    return visibility


@torch.no_grad()
def blend_occlusion_depth(render_depth, render_alpha, fallback, lo=0.3, hi=0.7):
    has_render = render_alpha > 1e-4
    has_fallback = fallback > 1e-4
    weight = ((render_alpha - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)
    both = weight * render_depth + (1.0 - weight) * fallback
    only_render = torch.where(render_alpha > lo, render_depth, torch.zeros_like(render_depth))
    return torch.where(has_render & has_fallback, both,
                       torch.where(has_render, only_render,
                                   torch.where(has_fallback, fallback, torch.zeros_like(fallback))))


def alpha_normalized_depth(depth, alpha):
    return torch.where(alpha > 1e-4, depth / alpha.clamp_min(1e-4), torch.zeros_like(depth))


def camera_centres(extr):
    rotation, translation = extr[:, :3, :3], extr[:, :3, 3:4]
    return -(rotation.transpose(1, 2) @ translation).squeeze(-1)


def render_reference_views(data, xyz, rot, scale, opacity, rgb, bg_color):
    images, depths, alphas = [], [], []
    for view in range(data["ref"]["image"].shape[1]):
        image, depth, alpha = renderThuman_R(
            data, 0, view, xyz[0], rgb[0], rot[0], scale[0], opacity[0], bg_color=bg_color)
        images.append(image)
        depths.append(depth)
        alphas.append(alpha)
    return (torch.stack(images, 0).float(), torch.stack(depths, 0).float(),
            torch.stack(alphas, 0).float())


class Stage1OcclusionAwareMVF(MVF):
    def __init__(self, in_ch=32, hidden_dim=128):
        super().__init__(in_ch=in_ch, hidden_dim=hidden_dim)
        self.depth_attn_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, feat_sampled, visibility):
        hidden_and_logit = self.weight_fc(torch.cat([feat_sampled, visibility], dim=-1))
        hidden, learned_logit = hidden_and_logit[..., :self.in_ch], hidden_and_logit[..., -1:]
        depth_score = visibility.clamp(1e-4, 1.0)
        logit = learned_logit + torch.log(depth_score) * F.softplus(self.depth_attn_scale)
        occlusion = visibility.detach().clamp(0.0, 1.0)
        best = occlusion.max(dim=1, keepdim=True).values
        logit = logit + torch.where(best >= 0.05, torch.log(occlusion.clamp_min(1e-4)),
                                    torch.zeros_like(occlusion))
        logit = logit.masked_fill((best >= 0.5) & (occlusion < 0.5), -1.0e4)
        attention = torch.softmax(logit, dim=1)
        return torch.sum(hidden * attention, dim=1), attention


class Stage2OcclusionAwareMVF(MVF):
    def __init__(self, in_ch=64, hidden_dim=128):
        super().__init__(in_ch=in_ch, hidden_dim=hidden_dim)
        self.use_occlusion = True

    def forward(self, feat_sampled, visibility):
        if not self.use_occlusion:
            return MVF.forward(self, feat_sampled, visibility)
        hidden_and_logit = self.weight_fc(torch.cat([feat_sampled, visibility], dim=-1))
        hidden, learned_logit = hidden_and_logit[..., :self.in_ch], hidden_and_logit[..., -1:]
        occlusion = visibility.detach().clamp(0.0, 1.0)
        best = occlusion.max(dim=1, keepdim=True).values
        logit = torch.where(best >= 0.05, learned_logit + torch.log(occlusion.clamp_min(1e-4)),
                            torch.clamp(visibility * learned_logit, 0, 1))
        logit = logit.masked_fill((best >= 0.5) & (occlusion < 0.5), -1.0e4)
        attention = torch.softmax(logit, dim=1)
        return torch.sum(hidden * attention, dim=1), attention


def zero_last_linear(seq):
    last = [module for module in seq.modules() if isinstance(module, nn.Linear)][-1]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return seq


def mlp(in_dim, out_dim, hidden=128, zero_last=False):
    net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=False),
                        nn.Linear(hidden, hidden), nn.ReLU(inplace=False),
                        nn.Linear(hidden, out_dim))
    return zero_last_linear(net) if zero_last else net


def cross_view_disagreement(feature):
    return (feature - feature.mean(dim=1, keepdim=True)).square().mean(dim=-1, keepdim=True)


class ViewConfidenceNet(nn.Module):
    def __init__(self, feature_dim=64, hidden=96):
        super().__init__()
        self.net = mlp(feature_dim + 2, 4, hidden)

    def forward(self, feature, visibility):
        output = self.net(torch.cat((feature, visibility, cross_view_disagreement(feature)), dim=-1))
        return torch.sigmoid(output[..., :1]), output[..., 1:]


class GeometryAppearanceFusion(nn.Module):
    def __init__(self, feature_dim=64, hidden=128):
        super().__init__()
        self.state_net = mlp(feature_dim + 3, 3, hidden)
        self.geo_logit = mlp(feature_dim + 3, 1, hidden)
        self.app_logit = mlp(feature_dim + 3, 1, hidden)

    def forward(self, feature, visibility, confidence):
        inputs = torch.cat((feature, visibility, confidence, cross_view_disagreement(feature)), dim=-1)
        state = torch.softmax(self.state_net(inputs), dim=-1)
        neg_inf = torch.finfo(feature.dtype).min
        geo_logits = self.geo_logit(inputs)
        app_logits = self.app_logit(inputs)
        geo_logits = torch.where(visibility > 1e-5, geo_logits, torch.full_like(geo_logits, neg_inf))
        app_logits = torch.where(visibility > 1e-5, app_logits, torch.full_like(app_logits, neg_inf))
        geo_feature = torch.sum(torch.softmax(geo_logits, dim=1) * feature, dim=1)
        app_feature = torch.sum(torch.softmax(app_logits, dim=1) * feature, dim=1)
        return geo_feature, app_feature, state


class GeometryAppearanceResidualHead(nn.Module):
    def __init__(self, point_feature_dim=64, pixel_feature_dim=64, hidden=160,
                 max_xyz_offset=0.025, max_log_scale=0.15):
        super().__init__()
        in_dim = point_feature_dim + pixel_feature_dim
        self.xyz_head = mlp(in_dim, 3, hidden, zero_last=True)
        self.geometry = mlp(in_dim, 7, hidden, zero_last=True)
        self.appearance = mlp(in_dim, 5, hidden, zero_last=True)
        self.max_xyz_offset = float(max_xyz_offset)
        self.max_log_scale = float(max_log_scale)

    def forward_xyz(self, point_feature, geo_feature):
        inputs = torch.cat((point_feature, geo_feature), dim=-1)
        return torch.tanh(self.xyz_head(inputs)) * self.max_xyz_offset

    def forward_attr(self, point_feature, geo_feature, app_feature):
        geo_inputs = torch.cat((point_feature, geo_feature), dim=-1)
        app_inputs = torch.cat((point_feature, app_feature), dim=-1)
        geometry, appearance = self.geometry(geo_inputs), self.appearance(app_inputs)
        return {
            "rot": geometry[..., :4],
            "log_scale": torch.tanh(geometry[..., 4:7]) * self.max_log_scale,
            "opacity": appearance[..., 4:5],
            "rgb": torch.tanh(appearance[..., :3]) * 0.25,
            "uncertainty": F.softplus(appearance[..., 3:4]),
        }


@torch.no_grad()
def best_view_camera_centres(points, centres, visibility):
    view_count, point_count = centres.shape[0], points.shape[1]
    distance = (points[0][None] - centres[:, None]).norm(dim=-1)
    best = (visibility.reshape(view_count, point_count) - 1e-3 * distance).argmax(dim=0)
    return centres[best]


def ray_hypothesis_cost(feat_map, hypothesis, visibility, extrinsic, intrinsic, height, width, projector):
    features, _ = projector.sample_projected(hypothesis, extrinsic, intrinsic, height, width, feat_map, None)
    features = F.normalize(features, dim=-1)
    weights = visibility[:, :, None]
    weight_sum = weights.sum(0).clamp_min(1e-6)
    mean = (weights * features).sum(0) / weight_sum
    return (weights * (features - mean.unsqueeze(0)).square()).sum(0).sum(-1) / weight_sum.squeeze(-1)


class RayConstrainedDepthCorrection(nn.Module):
    def __init__(self, num_hyp=6, max_offset=0.01, init_temp=0.05, hidden=32, min_views=2):
        super().__init__()
        self.register_buffer("offsets", torch.linspace(-float(max_offset), float(max_offset),
                                                       int(num_hyp)), persistent=False)
        self.log_temp = nn.Parameter(torch.tensor(math.log(float(init_temp))))
        self.gate = zero_last_linear(nn.Sequential(
            nn.Linear(int(num_hyp) + 3, hidden), nn.ReLU(inplace=False), nn.Linear(hidden, 1)))
        self.min_views = float(min_views)

    def forward(self, xyz, feat_map, extr, intr, ray_origins, visibility, projector, height, width):
        point_count, view_count, hyp_count = xyz.shape[1], extr.shape[0], self.offsets.numel()
        points = xyz[0]
        weights = visibility.detach().reshape(view_count, point_count)
        with torch.no_grad():
            ray = F.normalize(points.detach() - ray_origins, dim=-1)
        costs = []
        for hyp_index in range(hyp_count):
            hypothesis = (points + self.offsets[hyp_index] * ray).unsqueeze(0)
            costs.append(run_with_checkpoint_if_needed(
                ray_hypothesis_cost,
                (feat_map, hypothesis, weights, extr, intr, height, width, projector)))
        cost = torch.stack(costs, dim=-1)
        probability = torch.softmax(-cost / self.log_temp.exp(), dim=-1)
        offset = (probability * self.offsets[None]).sum(-1)
        entropy = -(probability * probability.clamp_min(1e-8).log()).sum(-1, keepdim=True) / math.log(hyp_count)
        gate_input = torch.cat((
            (cost - cost.mean(-1, keepdim=True)) / (cost.std(-1, keepdim=True) + 1e-6),
            cost.min(-1, keepdim=True).values, entropy,
            weights.sum(0, keepdim=True).transpose(0, 1) / view_count), dim=-1)
        gate = torch.tanh(self.gate(gate_input)).squeeze(-1)
        enough_views = (weights.sum(0) >= self.min_views).to(points.dtype)
        delta = gate * offset * enough_views
        return xyz + (delta[:, None] * ray)[None]


class VisibilityUpdateHead(nn.Module):
    def __init__(self, point_dim, feat_dim, hidden=128, max_xyz=0.03, max_log_scale=0.15, max_rgb=0.25):
        super().__init__()
        self.net = zero_last_linear(nn.Sequential(
            nn.Linear(point_dim + 2 * feat_dim + 6 + 4, hidden), nn.ReLU(inplace=False),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=False), nn.Linear(hidden, 10)))
        self.max_xyz = float(max_xyz)
        self.max_log_scale = float(max_log_scale)
        self.max_rgb = float(max_rgb)

    def predict_update_chunk(self, point_feat, feat_old, feat_new, rgb_old, rgb_new, vis_old, vis_new):
        vis_old = vis_old.detach().squeeze(-1)
        vis_new = vis_new.detach().squeeze(-1)
        vis_stats = torch.stack((
            vis_old.mean(1), vis_new.mean(1), (vis_new > 0.5).float().mean(1),
            (vis_new - vis_old).abs().mean(1)), dim=-1)
        output = self.net(torch.cat((
            F.layer_norm(point_feat, (point_feat.shape[-1],)),
            F.layer_norm(feat_old, (feat_old.shape[-1],)),
            F.layer_norm(feat_new - feat_old, (feat_new.shape[-1],)),
            rgb_new - rgb_old, rgb_old, vis_stats), dim=-1))
        return (torch.tanh(output[..., 0:3]) * self.max_xyz,
                torch.tanh(output[..., 3:6]) * self.max_log_scale,
                output[..., 6:7],
                torch.tanh(output[..., 7:10]) * self.max_rgb)

    def forward(self, point_feat, feat_old, feat_new, rgb_old, rgb_new, vis_old, vis_new,
                chunk=FUSE_POINT_CHUNK):
        parts = [[] for _ in range(4)]
        point_count = point_feat.shape[1]
        for start in range(0, point_count, int(chunk)):
            end = min(point_count, start + int(chunk))
            output = run_with_checkpoint_if_needed(self.predict_update_chunk, (
                point_feat[:, start:end], feat_old[:, start:end], feat_new[:, start:end],
                rgb_old[:, start:end], rgb_new[:, start:end],
                vis_old[:, :, start:end], vis_new[:, :, start:end]))
            for bucket, piece in zip(parts, output):
                bucket.append(piece)
        keys = ("xyz", "log_scale", "opacity", "rgb")
        return {key: torch.cat(bucket, dim=1) for key, bucket in zip(keys, parts)}


def apply_visibility_update(xyz, scale, opacity, rgb, delta):
    xyz = xyz + delta["xyz"]
    scale = scale * torch.exp(delta["log_scale"])
    opacity_logit = torch.logit(opacity.clamp(1e-4, 1 - 1e-4))
    opacity = opacity + (torch.sigmoid(opacity_logit + delta["opacity"]) - torch.sigmoid(opacity_logit))
    rgb = rgb + ((rgb + delta["rgb"]).clamp(0, 1) - rgb.clamp(0, 1))
    return xyz, scale, opacity, rgb


def projection_grid(projector, points, extrinsic, intrinsic, height, width):
    _, normalized_uv, _ = projector.project(points, extrinsic, intrinsic, height, width)
    return normalized_uv.reshape(-1, 1, *normalized_uv.shape[-2:])


def sample_map_at_grid(feat_map, grid):
    sampled = F.grid_sample(feat_map, grid, align_corners=False)
    return sampled.squeeze(2).permute(0, 2, 1)


def fuse_stage1_in_chunks(projector, mvf, points, extr, intr, height, width, feat_map, image,
                visibility, use_occlusion, baseline_forward, chunk=FUSE_POINT_CHUNK):
    grid = projection_grid(projector, points, extr, intr, height, width)
    point_count = grid.shape[2]
    has_image = image is not None
    fused_parts, rgb_parts = [], []

    def fuse_one_chunk(feat_map, image, grid_chunk, vis_chunk):
        feature = sample_map_at_grid(feat_map, grid_chunk).unsqueeze(0)
        if use_occlusion:
            fused, attention = mvf(feature, vis_chunk)
        else:
            fused, attention = baseline_forward(mvf, feature, vis_chunk)
        if not has_image:
            return fused
        rgb = sample_map_at_grid(image, grid_chunk).unsqueeze(0)
        return fused, (attention * rgb).sum(dim=1)

    for start in range(0, point_count, int(chunk)):
        end = min(point_count, start + int(chunk))
        args = (feat_map, image if has_image else feat_map,
                grid[:, :, start:end, :], visibility[:, :, start:end])
        output = run_with_checkpoint_if_needed(fuse_one_chunk, args)
        if not has_image:
            fused_parts.append(output)
        else:
            fused_chunk, rgb_chunk = output
            fused_parts.append(fused_chunk)
            rgb_parts.append(rgb_chunk)
    fused = torch.cat(fused_parts, dim=1)
    rgb = torch.cat(rgb_parts, dim=1) if has_image else None
    return fused, rgb


def residual_deltas_xyz(confidence_net, fusion, head, feature, point, visibility,
                        chunk=FUSE_POINT_CHUNK):
    def predict_delta_chunk(feature_chunk, point_chunk, vis_chunk):
        confidence, _ = confidence_net(feature_chunk, vis_chunk)
        geo_feature, _, _ = fusion(feature_chunk, vis_chunk, confidence)
        return head.forward_xyz(point_chunk, geo_feature)

    parts = []
    point_count = feature.shape[2]
    for start in range(0, point_count, int(chunk)):
        end = min(point_count, start + int(chunk))
        parts.append(run_with_checkpoint_if_needed(predict_delta_chunk, (
            feature[:, :, start:end], point[:, start:end], visibility[:, :, start:end])))
    return torch.cat(parts, dim=1)


def residual_deltas_attr(confidence_net, fusion, head, feature, point, visibility,
                         chunk=FUSE_POINT_CHUNK):
    def predict_delta_chunk(feature_chunk, point_chunk, vis_chunk):
        confidence, _ = confidence_net(feature_chunk, vis_chunk)
        geo_feature, app_feature, _ = fusion(feature_chunk, vis_chunk, confidence)
        delta = head.forward_attr(point_chunk, geo_feature, app_feature)
        return (delta["rot"], delta["log_scale"], delta["opacity"],
                delta["rgb"], delta["uncertainty"])

    parts = [[] for _ in range(5)]
    point_count = feature.shape[2]
    for start in range(0, point_count, int(chunk)):
        end = min(point_count, start + int(chunk))
        output = run_with_checkpoint_if_needed(predict_delta_chunk, (
            feature[:, :, start:end], point[:, start:end], visibility[:, :, start:end]))
        for bucket, piece in zip(parts, output):
            bucket.append(piece)
    keys = ("rot", "log_scale", "opacity", "rgb", "uncertainty")
    return {key: torch.cat(bucket, dim=1) for key, bucket in zip(keys, parts)}
