from .models import SegFaceCeleb


def get_model(backbone, input_resolution, model):
    if backbone == "segface_celeb":
        return SegFaceCeleb(input_resolution, model)
    raise ValueError(
        f"backbone {backbone!r} is not vendored in this minimal copy "
        f"(only 'segface_celeb', i.e. the CelebAMask-HQ 19-class variant)"
    )
