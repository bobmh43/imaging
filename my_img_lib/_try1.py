import os
from importlib import resources
import itertools

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from my_img_lib import filt

print("hello world from my_img_lib.try1")

# creating and saving disc.png
# IMG_SIZE = 256
# CENTER = IMG_SIZE // 2
# DISC_R = 100
# x = np.tile(np.arange(IMG_SIZE).reshape((-1, 1)), (1, IMG_SIZE))
# y = x.T
# disc_arr = (x - CENTER)**2 + (y - CENTER)**2 < DISC_R**2
# disc_arr = disc_arr.astype(np.uint8) * 180
# disc_arr = filt.gaussian_filt(disc_arr, 2)
# disc_im = Image.fromarray(disc_arr)
# #print(os.getcwd())
# disc_im.save(os.path.join("my_img_lib", "resources", "disc.png"))

# analyzing the histogram of cln1.gif
# with resources.open_binary("my_img_lib", "resources", "cln1.gif") as clown_file:
#     clown_im = Image.open(clown_file)
#     clown_arr = np.asarray(clown_im)
#     print(clown_arr)
#     Image.fromarray(clown_arr).show()
# # 2. Plot the histogram
#     plt.hist(np.ravel(clown_arr), bins=256, edgecolor='black', alpha=0.7, color='skyblue')

#     # 3. Add labels and title
#     plt.xlabel("Value")
#     plt.ylabel("Frequency")
#     plt.title("Histogram of raster of indices")

#     # 4. Display the plot
#     plt.grid(axis='y', alpha=0.75) # Add a grid for better readability
#     plt.show()
#     clown_im.close()

# playing with palettes
# with resources.open_binary("my_img_lib", "resources", "disc.png") as disc_file:
#     im1 = Image.open(disc_file)
#     im1.show()
#     im_arr = np.asarray(im1)
#     m = np.min(im_arr)
#     M = np.max(im_arr)
#     im_arr = (im_arr - m) / (M - m)
#     im_arr = np.round(im_arr).astype(np.uint8)
#     im2 = Image.fromarray(im_arr)
#     print(im2.mode)
#     im2.putpalette([0, 0, 0, 235, 64, 52])
#     im2.show()
#     im3 = im2.convert()
#     print(im3.mode) #RGB
#     im3.show()

def _add_border(im_arr: np.ndarray, f: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  '''enlarges the im_arr by a border that is half a filter size. border_type is one of "black", "extend", "mirror", "repeat"'''
  K, L = f.shape
  K, L = K // 2, L //2
  H, W = im_arr.shape
  arr_new = np.zeros((2*K+H, 2*L+W), dtype=im_arr.dtype)
  arr_new[K:H+K, L:W+L] = im_arr
  if border_type == "constant":
    pass
  elif border_type == "replicate":
    arr_new[0:K] = arr_new[K]
    arr_new[H+K:H+2*K] = arr_new[H+K-1]
    arr_new[:, 0:L] = arr_new[:, L:L+1] #because of broadcasting rules
    arr_new[:, W+L:W+2*L] = arr_new[:, W+L-1:W+L]
  elif border_type == "reflect":
    arr_new[0:K] = arr_new[2*K-1:K-1:-1]
    arr_new[H+K:H+2*K] = arr_new[H+K-1:H-1:-1]
    arr_new[:, 0:L] = arr_new[:, 2*L-1:L-1:-1] #because of broadcasting rules
    arr_new[:, W+L:W+2*L] = arr_new[:, W+L-1:W-1:-1]
  elif border_type == "wrap":
    arr_new[0:K] = arr_new[H:H+K]
    arr_new[H+K:H+2*K] = arr_new[K:2*K]
    arr_new[:, 0:L] = arr_new[:, W:W+L] #because of broadcasting rules
    arr_new[:, W+L:W+2*L] = arr_new[:, L:2*L]
  return arr_new

def _linear_filt(im_arr: np.ndarray, f: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  '''precondition:
          `filt` must be a 2d array
          if filter weights are all positive, then filter's sum = 1
          else: filter weights are scaled such that the max of positive and negative sums is 1
      postcondition:
          numpy version. Purely performs a convolution/multiplication
          Does not guarantee the resulting array's elements are within range, are positive or are even integers'''
  H, W = im_arr.shape
  s, t = f.shape
  padded_im = _add_border(im_arr, f, border_type) #extending the border (handling it properly)
  expanded_im = np.vstack(tuple(padded_im[np.newaxis, 0+i:H+i, 0+j:W+j] for i, j in itertools.product(range(s), range(t))))
  matching_kernel = f.flatten().reshape(-1, 1, 1)
  res = np.sum(expanded_im * matching_kernel, axis=0)
  return res

im_arr = np.zeros((3, 3))
im_arr[1, 1] = 1
f = np.arange(9).reshape((3, 3))
f = f / np.sum(f)
print(im_arr)
print(f)
print(_linear_filt(im_arr, f))





