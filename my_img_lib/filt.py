'''
From Chapter 5  - Filters - Principles of Digital Image Processing: Fundamental Techniques
'''
from importlib import resources

from PIL import Image
import numpy as np

#helper functions
def _gaussian_1d(sigma: float) -> np.ndarray:
  ''' returns a discrete gaussian filter.
  Specifically, an np.ndarray of dtype float of gaussian values from -3*sigma to 3*sigma, normalized so that the sum is 1'''
  center = round(3 * sigma)
  res = np.arange(-center, center + 1)
  res = np.exp(np.square(res) / (-2 * sigma**2))
  return res / np.sum(res)

def _gaussian_2nd_deriv_1d(sigma: float) -> np.ndarray:
  ''' returns a discrete approximation of the second derivative of the gaussian.
  Specifically, an np.ndarray of dtype float of gaussian values from -3*sigma to 3*sigma, normalized so that the positive and negative sum are both close to 1'''
  center = round(3 * sigma)
  x = np.arange(-center, center + 1)
  res = np.exp(np.square(x) / (-2 * sigma**2))
  fctr = np.square(x) / sigma**4 - 1 / sigma**2
  res = fctr * res
  scale = max(np.sum(res[res >= 0]), -np.sum(res[res < 0]))
  return res / scale

def _add_border(im_arr: np.ndarray, filt: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  '''enlarges the im_arr by a border that is half a filter size. border_type is one of "black", "extend", "mirror", "repeat"'''
  K, L = filt.shape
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

import functools
def abs_round(filt_func):
  '''is a decorator that abs's and rounds the output of a _filt()'''
  @functools.wraps(filt_func) #adds __name__ and __doc__
  def wrapper(*args, **kwargs):
    x = filt_func(*args, **kwargs)
    return abs(x).astype(np.uint8)
  return wrapper

def _linear_filt(im_arr: np.ndarray, filt: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  '''precondition:
          `filt` must be a 2d array
          if filter weights are all positive, then filter's sum = 1
          else: filter weights are scaled such that the max of positive and negative sums is 1
      postcondition:
          numpy version. Purely performs a convolution/multiplication
          Does not guarantee the resulting array's elements are within range, are positive or are even integers'''
  im_arr_new = np.zeros(im_arr.shape)
  im_arr = _add_border(im_arr, filt, border_type) #extending the border (handling it properly)
  a, b = filt.shape
  K, L = a // 2, b // 2
  H, W = im_arr.shape
  for r in range(K, H-K):
    for c in range(L, W-L):
      #print(r, c)
      im_arr_new[r - K , c - L] = np.sum(im_arr[(r-K):(r+K+1), (c-L):(c+L+1)] * filt)
  return im_arr_new

@abs_round
def linear_filt(im_arr: np.ndarray, filt: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  '''precondition:
          if filter weights are all positive, then filter's sum = 1
          else: filter weights are scaled such that the max of positive and negative sums is 1
      postcondition:
          ensures that the output is positive and integral (dtype np.uint8)'''
  return _linear_filt(im_arr, filt, border_type)

def _gaussian_filt(im_arr: np.ndarray, sigma: float, border_type: str = "replicate") -> np.ndarray:
  '''applies a linear gaussian filter with size 6*sigma + 1 in both directions'''
  g = _gaussian_1d(sigma)
  g_x = g.reshape((1, -1))
  g_y = g.reshape((-1, 1))
  tmp = _linear_filt(im_arr, g_x, border_type)
  return _linear_filt(tmp, g_y)

@abs_round
def gaussian_filt(im_arr: np.ndarray, sigma: float, border_type: str = "replicate") -> np.ndarray:
  '''postcondition:
          ensures that the output is positive and integral (dtype np.uint8)'''
  return _gaussian_filt(im_arr, sigma, border_type)

def _laplacian_filt(im_arr: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  filt = np.array([[0, 1, 0],
                     [1, -4, 1],
                     [0, 1, 0]])
  filt = filt / 4
  return _linear_filt(im_arr, filt, border_type)

@abs_round
def laplacian_filt(im_arr: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  '''postcondition:
          ensures that the output is positive and integral (dtype np.uint8)'''
  return _laplacian_filt(im_arr, border_type)    


def _LoG_filt(im_arr: np.ndarray, sigma: float, border_type: str = "replicate") -> np.ndarray:
  _ = _gaussian_filt(im_arr, sigma, border_type)
  return _laplacian_filt(_, border_type)  

@abs_round
def LoG_filt(im_arr: np.ndarray, sigma: float, border_type: str = "replicate") -> np.ndarray:
  '''postcondition:
          ensures that the output is positive and integral (dtype np.uint8)'''
  return _LoG_filt(im_arr, sigma, border_type)

def _LoG_filt2(im_arr: np.ndarray, sigma: float, border_type: str = "replicate") -> np.ndarray:
  '''second implementation, more complicated, more questionable'''
  g = _gaussian_1d(sigma)
  g_x = g.reshape((1, -1))
  g_y = g.reshape((-1, 1))

  f = _gaussian_2nd_deriv_1d(sigma)
  f_x = f.reshape((1, -1))
  f_y = f.reshape((-1, 1))

  tmp1 = _linear_filt(im_arr, g_x, border_type)
  tmp1 = _linear_filt(tmp1, f_y, border_type)
  tmp2 = _linear_filt(im_arr, g_y, border_type)
  tmp2 = _linear_filt(tmp2, f_x, border_type)
  return (tmp1 + tmp2)/2

@abs_round
def LoG_filt2(im_arr: np.ndarray, sigma: float, border_type: str = "replicate") -> np.ndarray:
  '''postcondition:
          ensures that the output is positive and integral (dtype np.uint8)'''
  return _LoG_filt2(im_arr, sigma, border_type)

def rank_filt(im_arr: np.ndarray, filt: np.ndarray, action: str, border_type: str = "replicate") -> np.ndarray:
  ''' action is one of "max,' "min", "median", all of which are weighted by the filter
    note: rounding will occur after the median is taken from a list of even length (weighted median)'''
  #for this function, we will work entirely in uint8
  filt = filt.astype(np.int32)
  res_arr = np.zeros_like(im_arr)
  im_arr = _add_border(im_arr, filt, border_type)
  K, L = filt.shape
  K, L = K // 2, L // 2
  H, W = im_arr.shape
  for r in range(K, H - K):
    for c in range(L, W -L):
      data_values = im_arr[(r - K):(r + K + 1), (c-L):(c+L+1)]
      if action == "max":
        res_arr[r-K, c-L] = np.max(data_values)
      elif action == "min":
        res_arr[r-K, c-L] = np.min(data_values)
      elif action == "median":
        data_weights = filt
        data_values = data_values.ravel()
        data_weights = data_weights.ravel()
        x = np.sort(np.repeat(data_values, data_weights))
        res_arr[r-K, c-L] = np.median(x).astype(np.uint8)
  return res_arr

def max_filt(im_arr: np.ndarray, size: int, border_type: str = "replicate") -> np.ndarray:
  '''wrapper functions for rank_filt()'''
  filt = np.ones((size, size))
  return rank_filt(im_arr, filt, "max", border_type)

def min_filt(im_arr: np.ndarray, size: int, border_type: str = "replicate") -> np.ndarray:
  '''wrapper functions for rank_filt()'''
  filt = np.ones((size, size))
  return rank_filt(im_arr, filt, "min", border_type)

def median_filt(im_arr: np.ndarray, size: int, border_type: str = "replicate") -> np.ndarray:
  '''wrapper functions for rank_filt()'''
  filt = np.ones((size, size))
  return rank_filt(im_arr, filt, "median", border_type)

def weighted_median_filt(im_arr: np.ndarray, filt: np.ndarray, border_type: str = "replicate") -> np.ndarray:
  '''wrapper functions for rank_filt()
      note: rounding will occur after the median is taken from a list of even length'''
  return rank_filt(im_arr, filt, "median", border_type)


#==============TEsting===============
def _helper_tests():
  res = _gaussian_1d(1)
  exp = np.array([0.00443305, 0.05400558, 0.24203623, 0.39905028, 0.24203623, 0.05400558, 0.00443305])
  assert np.allclose(res, exp)

  res = _gaussian_1d(2)
  exp = np.array([0.0022182 , 0.00877313, 0.02702316, 0.06482519, 0.12110939,
                  0.17621312, 0.19967563, 0.17621312, 0.12110939, 0.06482519,
                  0.02702316, 0.00877313, 0.0022182 ])
  assert np.allclose(res, exp)

  res = _gaussian_2nd_deriv_1d(1)
  exp = np.array([0.08887197,  0.40600585,  0.        , -1.        ,
                  0.        , 0.40600585,  0.08887197])
  assert np.allclose(res, exp)

  res = _gaussian_2nd_deriv_1d(2)
  exp = np.array([ 0.03824514,  0.099266  ,  0.17472046,  0.17463858,  0.        ,
                  -0.28483012, -0.43033975, -0.28483012,  0.        ,  0.17463858,
                   0.17472046,  0.099266  ,  0.03824514])
  assert np.allclose(res, exp)
  print("Passed _helper_tests! :)")

def _test_linear():
  im_arr = np.zeros((5, 5))
  im_arr[2, 2] = 100
  filt = np.ones((3,3))
  filt = filt / np.sum(filt)
  obs = _linear_filt(im_arr, filt)
  exp = np.array(
      [[ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ],
       [ 0.   , 11.111, 11.111, 11.111,  0.   ],
       [ 0.   , 11.111, 11.111, 11.111,  0.   ],
       [ 0.   , 11.111, 11.111, 11.111,  0.   ],
       [ 0.   ,  0.   ,  0.   ,  0.   ,  0.   ]])
  assert np.allclose(obs, exp)

  obs = linear_filt(im_arr, filt)
  exp = np.array(
      [[ 0,  0,  0,  0,  0],
        [ 0, 11, 11, 11,  0],
        [ 0, 11, 11, 11,  0],
        [ 0, 11, 11, 11,  0],
        [ 0,  0,  0,  0,  0]])
  assert np.allclose(obs, exp)

  print("Passed _test_linear :)")

def _test_gaussian():
  im_arr = np.zeros((13, 13), dtype=np.uint8)
  im_arr[6, 6] = 100
  obs = _gaussian_filt(im_arr, 1)
  exp = np.array([[0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.96520000e-03,
        2.39409000e-02, 1.07295800e-01, 1.76900900e-01, 1.07295800e-01,
        2.39409000e-02, 1.96520000e-03, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 2.39409000e-02,
        2.91660300e-01, 1.30713080e+00, 2.15509430e+00, 1.30713080e+00,
        2.91660300e-01, 2.39409000e-02, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.07295800e-01,
        1.30713080e+00, 5.85815360e+00, 9.65846250e+00, 5.85815360e+00,
        1.30713080e+00, 1.07295800e-01, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.76900900e-01,
        2.15509430e+00, 9.65846250e+00, 1.59241126e+01, 9.65846250e+00,
        2.15509430e+00, 1.76900900e-01, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.07295800e-01,
        1.30713080e+00, 5.85815360e+00, 9.65846250e+00, 5.85815360e+00,
        1.30713080e+00, 1.07295800e-01, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 2.39409000e-02,
        2.91660300e-01, 1.30713080e+00, 2.15509430e+00, 1.30713080e+00,
        2.91660300e-01, 2.39409000e-02, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.96520000e-03,
        2.39409000e-02, 1.07295800e-01, 1.76900900e-01, 1.07295800e-01,
        2.39409000e-02, 1.96520000e-03, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00],
       [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00,
        0.00000000e+00]])
  assert np.allclose(obs, exp)

  obs = gaussian_filt(im_arr, 1)
  exp = np.array([[ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  1,  2,  1,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  1,  5,  9,  5,  1,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  2,  9, 15,  9,  2,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  1,  5,  9,  5,  1,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  1,  2,  1,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
       [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]], dtype=np.uint8)
  assert np.allclose(obs, exp)

  print("passed _test_gaussian :)")

def _test_laplacian():
  im_arr = np.zeros((5, 5), dtype=np.uint8)
  im_arr[2, 2] = 100
  obs = _laplacian_filt(im_arr)
  exp = np.array([[   0.,    0.,    0.,    0.,    0.],
       [   0.,    0.,   25.,    0.,    0.],
       [   0.,   25., -100.,   25.,    0.],
       [   0.,    0.,   25.,    0.,    0.],
       [   0.,    0.,    0.,    0.,    0.]])
  assert np.allclose(obs, exp)

  obs = laplacian_filt(im_arr)
  exp = np.array([[  0,   0,   0,   0,   0],
       [  0,   0,  25,   0,   0],
       [  0,  25, 100,  25,   0],
       [  0,   0,  25,   0,   0],
       [  0,   0,   0,   0,   0]], dtype=np.uint8)
  assert np.allclose(obs, exp)


  print("passed _test_laplacian :)")

def _test_LoG(): #both LoG and LoG 2
  im_arr = np.zeros((13, 13), dtype=np.uint8)
  im_arr[6, 6] = 100
  obs = abs(_LoG_filt(im_arr, 1))
  exp = np.array([[0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 4.9130000e-04,
        5.9852000e-03, 2.6824000e-02, 4.4225200e-02, 2.6824000e-02,
        5.9852000e-03, 4.9130000e-04, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 4.9130000e-04, 1.0005300e-02,
        7.6289400e-02, 2.6969730e-01, 4.1552060e-01, 2.6969730e-01,
        7.6289400e-02, 1.0005300e-02, 4.9130000e-04, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 5.9852000e-03, 7.6289400e-02,
        3.7387560e-01, 7.9592030e-01, 9.5731190e-01, 7.9592030e-01,
        3.7387560e-01, 7.6289400e-02, 5.9852000e-03, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 2.6824000e-02, 2.6969730e-01,
        7.9592030e-01, 3.7535700e-01, 2.2095840e+00, 3.7535700e-01,
        7.9592030e-01, 2.6969730e-01, 2.6824000e-02, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 4.4225200e-02, 4.1552060e-01,
        9.5731190e-01, 2.2095840e+00, 6.2656501e+00, 2.2095840e+00,
        9.5731190e-01, 4.1552060e-01, 4.4225200e-02, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 2.6824000e-02, 2.6969730e-01,
        7.9592030e-01, 3.7535700e-01, 2.2095840e+00, 3.7535700e-01,
        7.9592030e-01, 2.6969730e-01, 2.6824000e-02, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 5.9852000e-03, 7.6289400e-02,
        3.7387560e-01, 7.9592030e-01, 9.5731190e-01, 7.9592030e-01,
        3.7387560e-01, 7.6289400e-02, 5.9852000e-03, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 4.9130000e-04, 1.0005300e-02,
        7.6289400e-02, 2.6969730e-01, 4.1552060e-01, 2.6969730e-01,
        7.6289400e-02, 1.0005300e-02, 4.9130000e-04, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 4.9130000e-04,
        5.9852000e-03, 2.6824000e-02, 4.4225200e-02, 2.6824000e-02,
        5.9852000e-03, 4.9130000e-04, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00],
       [0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00, 0.0000000e+00, 0.0000000e+00, 0.0000000e+00,
        0.0000000e+00]])
  assert np.allclose(obs, exp)

  obs = LoG_filt(im_arr, 1)
  exp = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 2, 6, 2, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)
  assert np.allclose(obs, exp)

  print("passed _test_LoG :)")

def _try_LoGs():
  #boats_arr and gt_arr
  with resources.open_binary("my_img_lib", "resources", "boats.gif") as boats_file:
    boats_im = Image.open(boats_file)
    boats_arr = np.asarray(boats_im)
    boats_im.close()

  with resources.open_binary("my_img_lib", "resources", "gray_tiger.jpeg") as gt_file:
    gt_im = Image.open(gt_file).convert("L")
    gt_arr = np.asarray(gt_im)
    gt_im.close()

  im_arr = boats_arr
  x = LoG_filt(im_arr, 1)
  print("boats after LoG version 1: \nmax pixel value, min, total\n", np.max(x), np.min(x), np.sum(x))
  Image.fromarray(x * 3).show()
  x = LoG_filt2(im_arr, 1)
  print("boats after LoG version 2: \nmax pixel value, min, total\n", np.max(x), np.min(x), np.sum(x))
  Image.fromarray(x).show()

  im_arr2 = gt_arr
  x = LoG_filt(im_arr2, 1)
  print("gray_tiger after LoG version 1: \nmax pixel value, min, total\n", np.max(x), np.min(x), np.sum(x))
  Image.fromarray(x * 3).show()
  x = LoG_filt2(im_arr2, 1)
  print("gray_tiger after LoG version 2: \nmax pixel value, min, total\n", np.max(x), np.min(x), np.sum(x))
  Image.fromarray(x).show()

#big note: assumes that the borders are not handled properly!!
def _test_ranks():
  im_arr = np.zeros((5,5), dtype=np.uint8)
  im_arr[:, 0:3] = 255
  obs = max_filt(im_arr, 3)
  exp = np.array(
      [[  255, 255, 255, 255,   0],
       [  255, 255, 255, 255,   0],
       [  255, 255, 255, 255,   0],
       [  255, 255, 255, 255,   0],
       [  255, 255, 255, 255,   0]])
  assert np.allclose(obs, exp)

  obs = min_filt(im_arr, 3)
  exp = np.array(
      [[  255, 255,   0,   0,   0],
       [  255, 255,   0,   0,   0],
       [  255, 255,   0,   0,   0],
       [  255, 255,   0,   0,   0],
       [  255, 255,   0,   0,   0]])
  assert np.allclose(obs, exp)

  obs = median_filt(im_arr, 3)
  exp = im_arr
  assert np.allclose(obs, exp)

  filt = np.array([[0, 1, 0],
                    [1, 1, 1],
                    [0, 1, 0]])
  obs = weighted_median_filt(im_arr, filt)
  assert np.allclose(obs, exp)

  print("passed _test_ranks :)")

def main():
  _helper_tests()
  _test_linear()
  _test_gaussian()
  _test_laplacian()
  _test_LoG()
  _test_ranks()
  print("Passed tests! :)")

  #print("Here's an additional LoG test")
  #_try_LoGs()

if __name__ == "__main__":
  main()