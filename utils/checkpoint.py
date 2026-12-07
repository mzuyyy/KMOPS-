"""Load transfer-learning weights with explicit architecture checks."""
import torch

from .cuboid import corner_interpolation


def load_pretrained_model(model, path, allow_class_head_mismatch=False,
                          uncertainty_enabled=False, expand_cuboid_keypoints=False):
    state = torch.load(path, map_location='cpu', weights_only=False)
    state = state.get('state_dict', state)
    reference = model.state_dict()
    model_state = {k.removeprefix('model.'): v for k, v in state.items()
                   if k.startswith('model.') or k in reference}
    if not model_state:
        raise RuntimeError('Checkpoint contains no KMOPS model tensors')
    skipped = set()
    expanded = set()
    interpolation = None
    keypoint_heads = {
        'decoder.keypoint_embedding.weight': 1,
        'decoder.enc_pose_head.layers.2.weight': 2,
        'decoder.enc_pose_head.layers.2.bias': 2,
        'decoder.enc_disp_head.layers.2.weight': 1,
        'decoder.enc_disp_head.layers.2.bias': 1,
        'decoder.enc_conf_head.layers.1.weight': 1,
        'decoder.enc_conf_head.layers.1.bias': 1,
        'decoder.enc_uncertainty_head.weight': 3,
        'decoder.enc_uncertainty_head.bias': 3,
    }
    if expand_cuboid_keypoints:
        source_embedding = model_state.get('decoder.keypoint_embedding.weight')
        target_embedding = reference.get('decoder.keypoint_embedding.weight')
        if source_embedding is None or target_embedding is None \
                or source_embedding.shape[0] != 8 or target_embedding.shape[0] not in (20, 32):
            raise RuntimeError('Cuboid checkpoint expansion requires an 8-point source and 20/32-point target')
        interpolation = torch.as_tensor(
            corner_interpolation(target_embedding.shape[0]), dtype=source_embedding.dtype)
    class_heads = ('decoder.enc_score_head.', 'decoder.dec_score_head.',
                   'decoder.denoising_class_embed.')
    for key, value in list(model_state.items()):
        if not torch.isfinite(value).all():
            raise RuntimeError(f'Nonfinite checkpoint tensor: {key}')
        if key in reference and value.shape != reference[key].shape:
            if interpolation is not None and key in keypoint_heads:
                channels = keypoint_heads[key]
                target = reference[key]
                if value.shape[0] != 8 * channels \
                        or target.shape[0] != len(interpolation) * channels \
                        or value.shape[1:] != target.shape[1:]:
                    raise RuntimeError(f'Unexpected cuboid expansion shape for {key}')
                reshaped = value.reshape(8, channels, -1)
                mapped = torch.einsum('nk,kcd->ncd', interpolation.to(value.dtype), reshaped)
                model_state[key] = mapped.reshape(target.shape)
                expanded.add(key)
                continue
            if not allow_class_head_mismatch or not key.startswith(class_heads):
                raise RuntimeError(f'Unexpected pretrained tensor shape for {key}: '
                                   f'{tuple(value.shape)} vs {tuple(reference[key].shape)}')
            skipped.add(key)
            del model_state[key]
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    expected_missing = skipped | ({k for k in reference if 'uncertainty_head' in k}
                                  if uncertainty_enabled else set())
    if not set(missing).issubset(expected_missing) or unexpected:
        raise RuntimeError(f'Pretrained checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    print(f'Initialized model from {path}; reinitialized class-head tensors: {sorted(skipped)}')
    if expanded:
        print(f'Interpolated eight-corner checkpoint into cuboid candidates: {sorted(expanded)}')
    return sorted(skipped)
