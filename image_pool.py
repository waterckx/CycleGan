import random
import torch


class ImagePool:
    """Replay buffer of 50 generated images (adapted from pytorch-CycleGAN-and-pix2pix).

    Used only when updating discriminators so D trains on a history of past fakes
    instead of only G's latest output.
    """

    def __init__(self):
        self.pool_size = 50
        self.num_imgs = 0
        # Persistent 50-image buffer across training steps: filled on line 28, read & overwritten on lines 34-35.
        self.images = []

    def query(self, images): 
        # Fresh local list per call (length == current batch size N, e.g. 1), NOT the 50-image buffer.
        return_images = []
        for image in images:
            # Iterating strips batch dim -> (3, H, W); unsqueeze(0) restores (1, 3, H, W) (PyTorch is NCHW, not NHWC).
            # detach() cuts the tensor off from G's autograd graph so D.backward() won't update G
            # and self.images won't retain 50 past computation graphs in GPU memory (OOM leak).
            image = torch.unsqueeze(image.detach(), 0)
            if self.num_imgs < self.pool_size:
                self.num_imgs += 1
                self.images.append(image)
                return_images.append(image)
            else:
                p = random.uniform(0, 1)
                if p > 0.5:
                    random_id = random.randint(0, self.pool_size - 1)
                    tmp = self.images[random_id].clone()
                    self.images[random_id] = image
                    return_images.append(tmp)
                else:
                    # Not 51: appends to local return_images (size N), NOT self.images (stays capped at 50).
                    return_images.append(image)
        # Right: concatenates N tensors of (1, 3, H, W) along dim 0 -> single (N, 3, H, W) batch tensor.
        return torch.cat(return_images, 0)
