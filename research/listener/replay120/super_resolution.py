"""Real-ESRGAN x2 RRDB inference with the original replay tile settings."""


def super_resolve(source, weights, destination):
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    import torch.nn.functional as F

    class DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(5):
                setattr(self, f'conv{i+1}', nn.Conv2d(64 + 32*i, 32 if i < 4 else 64, 3, 1, 1))

        def forward(self, x):
            parts = [x]
            for i in range(1, 5):
                parts.append(F.leaky_relu(getattr(self, f'conv{i}')(torch.cat(parts, 1)), 0.2))
            return x + 0.2 * self.conv5(torch.cat(parts, 1))

    class ResidualGroup(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

        def forward(self, x):
            return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))

    class RRDBNetX2(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = nn.Conv2d(12, 64, 3, 1, 1)
            self.body = nn.Sequential(*(ResidualGroup() for _ in range(23)))
            self.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_up1, self.conv_up2, self.conv_hr = (nn.Conv2d(64, 64, 3, 1, 1) for _ in range(3))
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

        def forward(self, x):
            feature = self.conv_first(F.pixel_unshuffle(x, 2))
            feature = feature + self.conv_body(self.body(feature))
            for conv in (self.conv_up1, self.conv_up2):
                feature = F.leaky_relu(conv(F.interpolate(feature, scale_factor=2, mode='nearest')), 0.2)
            return self.conv_last(F.leaky_relu(self.conv_hr(feature), 0.2))

    net = RRDBNetX2().eval()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    net.load_state_dict(state['params_ema'] if 'params_ema' in state else state['params'], strict=True)
    net.cuda().half()
    image = np.asarray(Image.open(source).convert('RGB')).copy()
    h, w = image.shape[:2]
    if min(h, w) < 2:
        raise ValueError("The portrait must be at least 2x2 pixels")
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255
    tensor = F.pad(tensor, (0, w % 2, 0, h % 2), mode='reflect')
    padded_h, padded_w = tensor.shape[-2:]
    output = np.empty((2*padded_h, 2*padded_w, 3), dtype=np.uint8)
    with torch.inference_mode():
        for y in range(0, padded_h, 192):
            for x in range(0, padded_w, 192):
                top, left = max(0, y-32), max(0, x-32)
                bottom, right = min(padded_h, y+192+32), min(padded_w, x+192+32)
                end_y, end_x = min(y+192, padded_h), min(x+192, padded_w)
                tile = net(tensor[:, :, top:bottom, left:right].to(device='cuda', dtype=torch.float16))
                tile = tile[0, :, (y-top)*2:(end_y-top)*2, (x-left)*2:(end_x-left)*2]
                output[y*2:end_y*2, x*2:end_x*2] = tile.float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(output[:h*2, :w*2]).save(destination)
    print(f"Real-ESRGAN x2: {w}x{h} -> {2*w}x{2*h}", flush=True)
