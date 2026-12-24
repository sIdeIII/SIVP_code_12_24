from __future__ import print_function, division

import argparse
import csv
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import lpips
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from config.config import Config
from lib.dataset_factory import build_dataset
from lib.loss import psnr, ssim
from lib.network_2 import HumanModel


def unpack_pred(ret):
    if isinstance(ret, (list, tuple)):
        return ret[0]
    return ret


def get_sample_name(data, sample_idx):
    sn = data["target"].get("sample_name", None)
    if sn is None:
        return "sample_{:06d}".format(sample_idx)
    if isinstance(sn, (list, tuple)):
        sn = sn[0]
    if isinstance(sn, bytes):
        sn = sn.decode("utf-8", errors="ignore")
    if torch.is_tensor(sn):
        sn = sn.item() if sn.numel() == 1 else str(sn)
    return str(sn)


class HumanRender:
    def __init__(self, cfg_file, phase, num_workers=2, max_samples=None,
                 save_images=False, out_dir=None, config_path=None):
        self.cfg = cfg_file
        self.phase = phase
        self.max_samples = max_samples
        self.save_images = save_images
        self.config_path = config_path
        self.bs = self.cfg.batch_size

        out_dir = Path(out_dir) if out_dir else Path("eval_results") / self.cfg.name
        self.out_dir = out_dir
        self.img_dir = out_dir / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.save_images:
            self.img_dir.mkdir(parents=True, exist_ok=True)

        self.model = HumanModel(self.cfg)
        self.dataset = build_dataset(self.cfg.dataset, phase=phase)
        self.loader = DataLoader(self.dataset, batch_size=1, shuffle=False,
                                 num_workers=num_workers, pin_memory=True)

        self.model.cuda()
        self.checkpoint_step = None
        if self.cfg.restore_ckpt:
            self.load_ckpt(self.cfg.restore_ckpt)
        self.model.eval()
        self.loss_fn_vgg = lpips.LPIPS(net="vgg").to(torch.device("cuda", torch.cuda.current_device()))

        logging.info("test phase=%s data_root=%s samples=%d",
                     phase, self.cfg.dataset.data_root, len(self.dataset))

    def infer_static(self):
        psnr_list, ssim_list, lpips_list, rows = [], [], [], []
        n = len(self.dataset) if self.max_samples is None else min(len(self.dataset), self.max_samples)
        for i, data in enumerate(tqdm(self.loader, total=n)):
            if i >= n:
                break
            data = self.fetch_data(data)
            with torch.no_grad():
                img_pred = unpack_pred(self.model(data, True))
                img_gt = data["target"]["image"]
                pv = psnr(img_pred, img_gt).mean().double().item()
                sv = ssim(img_pred, img_gt).mean().double().item()
                lv = self.loss_fn_vgg(img_pred, img_gt).mean().double().item()
            psnr_list.append(pv)
            ssim_list.append(sv)
            lpips_list.append(lv)
            name = get_sample_name(data, i)
            rows.append({"sample": name, "psnr": pv, "ssim": sv, "lpips": lv})
            if self.save_images:
                pred_np = (img_pred[0].detach().clamp(0, 1) * 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                gt_np = (img_gt[0].detach().clamp(0, 1) * 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                safe = name.replace("/", "_")
                cv2.imwrite(str(self.img_dir / ("%s_pred.jpg" % safe)), pred_np[:, :, ::-1])
                cv2.imwrite(str(self.img_dir / ("%s_gt.jpg" % safe)), gt_np[:, :, ::-1])

        summary = {
            "psnr": float(np.mean(psnr_list)) if psnr_list else None,
            "ssim": float(np.mean(ssim_list)) if ssim_list else None,
            "lpips": float(np.mean(lpips_list)) if lpips_list else None,
        }
        result = {
            "ckpt": self.cfg.restore_ckpt,
            "config": self.config_path,
            "model": "lib.network_2",
            "phase": self.phase,
            "checkpoint_step": self.checkpoint_step,
            "data_root": self.cfg.dataset.data_root,
            "ratio": self.cfg.dataset.ratio,
            "num_samples": len(psnr_list),
            "summary": summary,
        }
        with open(self.out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        with open(self.out_dir / "result.json", "w", encoding="utf-8") as f:
            json.dump({"psnr": summary["psnr"], "ssim": summary["ssim"],
                       "lpips": summary["lpips"], "samples": len(psnr_list)}, f, indent=2)
        with open(self.out_dir / "per_sample_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["sample", "psnr", "ssim", "lpips"])
            w.writeheader()
            w.writerows(rows)
        logging.info("PSNR=%.4f SSIM=%.4f LPIPS=%.4f  N=%d  out=%s",
                     summary["psnr"] or -1, summary["ssim"] or -1,
                     summary["lpips"] or -1, len(psnr_list), self.out_dir)

    def fetch_data(self, data):
        for view in ("ref", "target"):
            for item in data[view].keys():
                if isinstance(data[view][item], torch.Tensor):
                    data[view][item] = data[view][item].cuda()
        return data

    def load_ckpt(self, load_path):
        assert os.path.exists(load_path)
        logging.info(f"Loading checkpoint from {load_path} ...")
        ckpt = torch.load(load_path, map_location="cuda")
        self.model.load_state_dict(ckpt["network"], strict=True)
        self.checkpoint_step = int(ckpt.get("total_steps", 0)) if isinstance(ckpt, dict) else None
        logging.info(f"Parameter loading done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--phase", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--save_images", action="store_true")
    parser.add_argument("--opts", nargs="*", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s")

    builder = Config()
    builder.load(args.config)
    cfg = builder.get_cfg()
    cfg.defrost()
    if args.data_root:
        cfg.dataset.data_root = args.data_root
    cfg.restore_ckpt = args.ckpt
    cfg.batch_size = 1
    if args.opts:
        cfg.merge_from_list(args.opts)
    cfg.freeze()

    assert os.path.isfile(args.ckpt), "missing ckpt %s" % args.ckpt
    render = HumanRender(cfg, phase=args.phase, num_workers=args.num_workers,
                         max_samples=args.max_samples, save_images=args.save_images,
                         out_dir=args.out_dir, config_path=args.config)
    render.infer_static()
