"""Shared preprocessing for training, validation and single-image inference."""

from PIL import ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


def make_transform(training=False):
    operations = [
        transforms.Resize((128, 128), interpolation=InterpolationMode.BILINEAR),
    ]
    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Pad(24, padding_mode="reflect"),
            transforms.RandomRotation(15, interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(128),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        ])
    operations.append(transforms.ToTensor())
    return transforms.Compose(operations)


def prepare_image(image, transform):
    return transform(ImageOps.exif_transpose(image).convert("RGB"))


def leaf_transform(training=False):
    """Binary preprocessing; avoid crops that could remove the only visible leaf."""
    operations = [transforms.Resize((128, 128))]
    if training:
        operations.extend([transforms.RandomHorizontalFlip(),
                           transforms.ColorJitter(brightness=0.15, contrast=0.15)])
    return transforms.Compose(operations + [transforms.ToTensor()])
