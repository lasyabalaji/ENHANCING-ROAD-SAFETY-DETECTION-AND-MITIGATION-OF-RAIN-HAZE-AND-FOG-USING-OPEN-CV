import os
import time

import cv2
import numpy as np
import PIL.Image as Image

from rhfd.gf import guided_filter

# Large photos are scaled down so a request finishes in seconds, not minutes.
MAX_SIDE = 1024


class HazeRemoval(object):
    """Single image haze removal using the dark channel prior (He et al., 2009)."""

    def open_image(self, img_path):
        # convert('RGB') handles PNGs with an alpha channel and grayscale images
        img = Image.open(img_path).convert('RGB')
        scale = MAX_SIDE / float(max(img.size))
        if scale < 1:
            new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
            img = img.resize(new_size, Image.BILINEAR)
        self.src = np.array(img).astype(np.double) / 255.
        self.rows, self.cols, _ = self.src.shape

    @staticmethod
    def _min_filter(img, radius):
        # A (2r+1)x(2r+1) minimum filter is a grayscale erosion.
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        return cv2.erode(img.astype(np.float32), kernel).astype(np.double)

    def get_dark_channel(self, radius=7):
        print("Starting to compute dark channel prior...")
        start = time.time()
        self.dark = self._min_filter(self.src.min(axis=2), radius)
        print("time:", time.time() - start)

    def get_air_light(self):
        print("Starting to compute air light prior...")
        start = time.time()
        # Take the brightest 0.1% of pixels in the dark channel, then pick the
        # one among them with the highest intensity in the input image.
        num = max(1, int(self.rows * self.cols * 0.001))
        flat_dark = self.dark.ravel()
        candidates = np.argpartition(flat_dark, -num)[-num:]
        flat_src = self.src.reshape(-1, 3)
        brightest = candidates[flat_src[candidates].sum(axis=1).argmax()]
        self.Alight = flat_src[brightest]
        print("time:", time.time() - start)

    def get_transmission(self, radius=7, omega=0.95):
        print("Starting to compute transmission...")
        start = time.time()
        normalized = self.src / np.maximum(self.Alight, 1e-6)
        self.tran = 1. - omega * self._min_filter(normalized.min(axis=2), radius)
        print("time:", time.time() - start)

    def guided_filter(self, r=60, eps=0.001):
        print("Starting to compute guided filter transmission...")
        start = time.time()
        self.gtran = guided_filter(self.src, self.tran, r, eps)
        print("time:", time.time() - start)

    def recover(self, t0=0.1):
        print("Starting recovering...")
        start = time.time()
        t = np.maximum(self.gtran, t0)[:, :, np.newaxis]
        dst = (self.src - self.Alight) / t + self.Alight
        self.dst = np.clip(dst * 255, 0, 255).astype(np.uint8)
        print("time:", time.time() - start)

    def save(self, out_dir):
        def to_u8(img):
            return np.clip(img * 255, 0, 255).astype(np.uint8)

        # Air light is just 3 numbers, so show it as a solid colour swatch.
        light = np.tile(self.Alight, (self.rows, self.cols, 1))

        cv2.imwrite(os.path.join(out_dir, "src.jpg"), to_u8(self.src)[:, :, ::-1])
        cv2.imwrite(os.path.join(out_dir, "dark.jpg"), to_u8(self.dark))
        cv2.imwrite(os.path.join(out_dir, "light.jpg"), to_u8(light)[:, :, ::-1])
        cv2.imwrite(os.path.join(out_dir, "tran.jpg"), to_u8(self.tran))
        cv2.imwrite(os.path.join(out_dir, "gtran.jpg"), to_u8(self.gtran))
        cv2.imwrite(os.path.join(out_dir, "dst.jpg"), self.dst[:, :, ::-1])


def enhance(imgpath, out_dir):
    """Dehaze the image at imgpath and write all intermediate images to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    hr = HazeRemoval()
    hr.open_image(imgpath)
    hr.get_dark_channel()
    hr.get_air_light()
    hr.get_transmission()
    hr.guided_filter()
    hr.recover()
    hr.save(out_dir)
