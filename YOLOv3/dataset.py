import torch
from torch.utils.data import Dataset
from torchvision.ops import box_convert
import numpy as np
from YOLOv3.utils import (
    cells_to_bboxes,
    iou_width_height as iou,
    non_max_suppression as nms,
    plot_image
)

class DroneYOLODataset(Dataset):
    def __init__(
        self,
        hf_dataset,
        anchors,
        image_size=416,
        S=[13, 26, 52],
        C=1,
        transform=None,
    ):
        self.dataset = hf_dataset
        self.transform = transform
        self.S = S
        self.C = C
        self.image_size = image_size

        self.anchors = torch.tensor(anchors[0] + anchors[1] + anchors[2])
        self.num_anchors = self.anchors.shape[0]
        self.num_anchors_per_scale = self.num_anchors // 3
        self.ignore_iou_thresh = 0.5

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        image = np.array(item["image"].convert("RGB"))
        w, h = item["width"], item["height"]

        bboxes = torch.tensor(item["objects"]["bbox"], dtype=torch.float32)

        if bboxes.numel() == 0:
            bboxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        else:
            labels = torch.tensor(item["objects"]["category"], dtype=torch.long)

        # xywh (pixels) → normalized cxcywh
        bboxes = box_convert(bboxes, "xywh", "cxcywh")
        bboxes[:, [0, 2]] /= w
        bboxes[:, [1, 3]] /= h

        yolo_boxes = torch.cat(
            [bboxes, labels.unsqueeze(1)], dim=1
        ).tolist()  # [x,y,w,h,class]

        if self.transform:
            augmented = self.transform(
                image=image,
                bboxes=yolo_boxes,
            )
            image = augmented["image"]
            yolo_boxes = augmented["bboxes"]

        # Create YOLO targets
        targets = [torch.zeros((self.num_anchors_per_scale, S, S, 6)) for S in self.S]

        for box in yolo_boxes:
            x, y, w, h, cls = box
            iou_anchors = iou(torch.tensor([w, h]), self.anchors)
            anchor_indices = iou_anchors.argsort(descending=True)

            has_anchor = [False] * 3
            for anchor_idx in anchor_indices:
                scale_idx = anchor_idx // self.num_anchors_per_scale
                anchor_on_scale = anchor_idx % self.num_anchors_per_scale
                S = self.S[scale_idx]

                i, j = int(S * y), int(S * x)

                if targets[scale_idx][anchor_on_scale, i, j, 0] == 0 and not has_anchor[scale_idx]:
                    targets[scale_idx][anchor_on_scale, i, j, 0] = 1
                    targets[scale_idx][anchor_on_scale, i, j, 1:5] = torch.tensor(
                        [S * x - j, S * y - i, w * S, h * S]
                    )
                    targets[scale_idx][anchor_on_scale, i, j, 5] = int(cls)
                    has_anchor[scale_idx] = True

                elif iou_anchors[anchor_idx] > self.ignore_iou_thresh:
                    targets[scale_idx][anchor_on_scale, i, j, 0] = -1

        return image, tuple(targets)
                    
