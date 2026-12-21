"""Inventory helpers used by the C4 isolated-process adapter."""
import collections
import hashlib
import torch

def tensor_hash(tensor):
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()

def inventory(model):
    hashes = {}
    locations = collections.Counter()
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        hashes[name] = tensor_hash(tensor)
        locations[str(tensor.device) + ':' + str(tensor.dtype)] += 1
    for name, module in model.named_modules():
        state = getattr(getattr(module, 'weight', None), 'quant_state', None)
        if state is not None:
            for key, tensor in state.as_dict(packed=False).items():
                if isinstance(tensor, torch.Tensor):
                    hashes[name + '.quant_state.' + key] = tensor_hash(tensor)
                    locations[str(tensor.device) + ':' + str(tensor.dtype)] += 1
    return {'hashes': hashes, 'devices_and_dtypes': dict(locations),
            'device_map': getattr(model, 'hf_device_map', None),
            'model_device': str(model.device)}
