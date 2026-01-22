import albumentations as A
import cv2
import torch

from albumentations.pytorch import ToTensorV2
from YOLOv3.utils import seed_everything

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# seed_everything()  # If you want deterministic behavior
NUM_WORKERS = 4
BATCH_SIZE = 8
IMAGE_SIZE = 640
NUM_CLASSES = 1
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 5e-4
NUM_EPOCHS = 150
CONF_THRESHOLD = 0.25
MAP_IOU_THRESH = 0.5
NMS_IOU_THRESH = 0.45
S = [IMAGE_SIZE // 32, IMAGE_SIZE // 16, IMAGE_SIZE // 8]
PIN_MEMORY = True
LOAD_MODEL = True
SAVE_MODEL = True
CHECKPOINT_FILE = "checkpoint.pth.tar"


ANCHORS = [
    [(0.05, 0.04), (0.08, 0.06), (0.12, 0.10)],
    [(0.03, 0.03), (0.05, 0.04), (0.07, 0.06)],
    [(0.01, 0.01), (0.02, 0.02), (0.03, 0.03)],
] # Note these have been rescaled to be between [0, 1]


scale = 1.1
train_transforms = A.Compose(
    [
        A.LongestMaxSize(max_size=IMAGE_SIZE),
        A.PadIfNeeded(
            min_height=IMAGE_SIZE,
            min_width=IMAGE_SIZE,
            border_mode=cv2.BORDER_CONSTANT,
        ),

        # SAFE spatial transforms
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=10,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.5,
        ),

        # Drone-friendly photometric transforms
        A.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.1,
            p=0.4,
        ),

        A.Blur(blur_limit=3, p=0.1),
        A.CLAHE(p=0.1),

        A.Normalize(
            mean=[0, 0, 0],
            std=[1, 1, 1],
            max_pixel_value=255,
        ),
        ToTensorV2(),
    ],
    bbox_params=A.BboxParams(
        format="yolo",
        min_visibility=0.1, 
        label_fields=[],
    ),
)