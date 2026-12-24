from __future__ import annotations

import torch


def build_dataset(dataset_cfg, phase):
    loader = str(getattr(dataset_cfg, "loader", "renderpeople")).lower()
    if loader in ("thuman", "thuman2", "thuman2.0"):
        from lib.human_loader import HumanDataset as BaseDataset
        default_slice = True
    else:
        from lib.human_loader_rp import HumanDataset as BaseDataset
        default_slice = False
    slice_extrinsics = bool(getattr(dataset_cfg, "slice_extrinsics", default_slice))
    if not slice_extrinsics:
        return BaseDataset(dataset_cfg, phase=phase)

    class SlicedDataset(BaseDataset):
        def __getitem__(self, index):
            data = super().__getitem__(index)
            for part in ("ref", "target"):
                extr = data[part].get("extr")
                if torch.is_tensor(extr) and extr.shape[-2] == 4:
                    data[part]["extr"] = extr[..., :3, :]
            return data

    return SlicedDataset(dataset_cfg, phase=phase)
