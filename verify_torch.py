import torch
print("Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("Device Capability:", torch.cuda.get_device_capability())
print("Architecture List:", torch.cuda.get_arch_list())
