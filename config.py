from pathlib import Path


# Reproducibility
SEED = 42


# Paths
DATA_ROOT = Path("data/chest_xray")
TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR = DATA_ROOT / "val"
TEST_DIR = DATA_ROOT / "test"


# Images
IMG_SIZE = (224, 224) # works well with MobileNetV2/EfficientNetB0
BATCH_SIZE = 32


# Training
BASE_LR = 1e-4
EPOCHS = 20
BACKBONE = "efficientnetb0" # or "mobilenetv2" / "vgg16"
FREEZE_BACKBONE_EPOCHS = 3 # warmup with frozen backbone


# Artifacts
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
NUM_CLASSES = 2