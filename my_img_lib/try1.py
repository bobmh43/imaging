import os

import numpy as np
from PIL import Image

from my_img_lib import filt

print("hello world from my_img_lib.try1")
IMG_SIZE = 256
CENTER = IMG_SIZE // 2
DISC_R = 100
x = np.tile(np.arange(IMG_SIZE).reshape((-1, 1)), (1, IMG_SIZE))
y = x.T
disc_arr = (x - CENTER)**2 + (y - CENTER)**2 < DISC_R**2
disc_arr = disc_arr.astype(np.uint8) * 180
disc_arr = filt.gaussian_filt(disc_arr, 2)
disc_im = Image.fromarray(disc_arr)
#print(os.getcwd())
disc_im.save(os.path.join("my_img_lib", "resources", "disc.png"))




