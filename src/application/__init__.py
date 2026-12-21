"""Frozen PlantVillage and field representatives."""

LABELS = ("Early blight", "Late blight", "Healthy")
NAMES = {"efficientnetv2": "EfficientNetV2-B0", "mobilenetv2": "MobileNetV2", "baseline": "Custom CNN"}
PROFILES = {"champion": "efficientnetv2", "challenger": "mobilenetv2"}
FIELD_PROFILES = {"v2_champion": "mobilenetv2", "v2_challenger": "efficientnetv2"}
