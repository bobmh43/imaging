from importlib import resources
from typing import Tuple
import itertools
import functools

import numpy as np
from numpy.typing import NDArray
import numpy.ma as ma
from PIL import Image

from my_img_lib import _utils

def _reduce_se(se: NDArray[np.bool_] | ma.MaskedArray, center: Tuple[int, int]) -> Tuple[NDArray[np.bool_] | ma.MaskedArray, Tuple[int, int]]:
    '''Helper function that removes exta empty rows and columns in a BINARY structuring element.\n
       Returns a modified copy of `se` and `center`.'''
    if isinstance(se, ma.MaskedArray):
        if isinstance(se.mask, np.bool_): #ma.nomask
            return se, center
        while np.all(se.mask[0]):
            se = se[1:]
            center = (center[0]-1, center[1])
        while np.all(se.mask[-1]):
            se = se[0:-1]
        while np.all(se.mask[:, 0]):
            se = se[:, 1:]
            center = (center[0], center[1]-1)
        while np.all(se.mask[:, -1]):
            se = se[:, 0:-1]
    else: #boolean np array
        while np.all(np.logical_not(se[0])):
            se = se[1:]
            center = (center[0]-1, center[1])
        while np.all(np.logical_not(se[-1])):
            se = se[0:-1]
        while np.all(np.logical_not(se[:, 0])):
            se = se[:, 1:]
            center = (center[0], center[1]-1)
        while np.all(np.logical_not(se[:, -1])):
            se = se[:, 0:-1]
    return se.copy(), center

def dilate_b(im: NDArray[np.bool_], se: NDArray[np.bool_], center: Tuple[int, int]) -> NDArray[np.bool_]:
    '''Dilates a binary image using a binary structuring element. \n
       Binary images are represented as np bool arrays. \n
       Both the image `im` and the structuring element `se` are binary images'''
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border of falses
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = _utils._add_border(im, b, b, "black")

    # actual operation
    return np.logical_or.reduce([im_padded[b+r_0-r:b+H+r_0-r, b+c_0-c:b+W+c_0-c] 
                                 for r,c in itertools.product(range(se_H), range(se_W))
                                 if se[r,c]])

def erode_b(im: NDArray[np.bool_], se: NDArray[np.bool_], center: Tuple[int, int]) -> NDArray[np.bool_]:
    '''Erodes a binary image using a binary structuring element. \n
       Binary images are represented as np bool arrays. \n
       Both the image `im` and the structuring element `se` are binary images.\n
       NOTE: We assume that if the foreground extends to the image boundary, 
       it does not continue beyond the image boundary.'''
    # The assumption makes it easier to implement closing.
    ### And because of this boundary condition, we cannot simply use dilate_b() to implement this erode_b. Sad.
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border of falses
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = _utils._add_border(im, b, b, "black") ### This is the line. See the comment at the start.

    #actual operation
    return np.logical_and.reduce([im_padded[b+(r-r_0) : b+H+(r-r_0), b+(c-c_0) : b+W+(c-c_0)] 
                                  for r, c in itertools.product(range(se_H), range(se_W)) 
                                  if se[r, c]])


def opening_b(im: NDArray[np.bool_], se: NDArray[np.bool_], center: Tuple[int, int]) -> NDArray[np.bool_]:
    '''Performs morphological opening (erosion and then dilation using the same element)
    on the image `im` with the structuring element `se`, whose center is at `center`.'''
    return dilate_b(erode_b(im, se, center), se, center)


def closing_b(im: NDArray[np.bool_], se: NDArray[np.bool_], center: Tuple[int, int]) -> NDArray[np.bool_]:
    '''Performs morphological closing (dilation and then erosion using the same element)
    on the image `im` with the structuring element `se`, whose center is at `center`.'''
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border of falses
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = _utils._add_border(im, b, b, "black") ##All of this prep is so that the borders are handle properly. See the test case. 
    return erode_b(dilate_b(im_padded, se, center), se, center) [b:b+H, b:b+W]


def dilate_g(im: NDArray[np.int64], se: ma.MaskedArray, center: Tuple[int, int]) -> NDArray[np.int64]:
    '''Dilates a grayscale image `im` using a masked array `se` with center at `center`.'''
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border of falses
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = _utils._add_border(im, b, b, "black")

    #actual operation
    return np.max(
        [im_padded[b-(r-r_0) : b+H-(r-r_0), b-(c-c_0) : b+W-(c-c_0)] + se[r, c] 
         for r, c in itertools.product(range(se_H), range(se_W)) 
         if se[r, c] is not ma.masked], 
        axis=0)


def erode_g(im: NDArray[np.int64], se: ma.MaskedArray, center: Tuple[int, int]) -> NDArray[np.int64]:
    '''Erodes a grayscale image `im` using a masked array `se` with center at `center`.
        NOTE: We assume that if the foreground extends to the image boundary, 
        it does not continue beyond the image boundary.'''
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border of falses
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = _utils._add_border(im, b, b, "black")

    #actual operation
    return np.min(
        [im_padded[b+(r-r_0) : b+H+(r-r_0), b+(c-c_0) : b+W+(c-c_0)] - se[r, c] 
         for r, c in itertools.product(range(se_H), range(se_W)) 
         if se[r, c] is not ma.masked], 
        axis=0)


def opening_g(im: NDArray[np.int64], se: ma.MaskedArray, center: Tuple[int, int]) -> NDArray[np.int64]:
    '''Performs opening on a grayscale image `im` using a masked array `se` with center at `center`.
        NOTE: We assume that if the foreground extends to the image boundary, 
        it does not continue beyond the image boundary.'''
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border of falses
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = _utils._add_border(im, b, b, "black") ##All of this prep is so that the borders are handle properly. See the test case. 
    return dilate_g(erode_g(im_padded, se, center), se, center) [b:b+H, b:b+W]


def closing_g(im: NDArray[np.int64], se: ma.MaskedArray, center: Tuple[int, int]) -> NDArray[np.int64]:
    '''Performs opening on a grayscale image `im` using a masked array `se` with center at `center`.
        NOTE: We assume that if the foreground extends to the image boundary, 
        it does not continue beyond the image boundary.'''
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border of falses
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = _utils._add_border(im, b, b, "black") ##All of this prep is so that the borders are handle properly. See the test case. 
    return erode_g(dilate_g(im_padded, se, center), se, center) [b:b+H, b:b+W]



def hit_or_miss(im: NDArray[np.bool_], se: ma.MaskedArray, center: Tuple[int, int], 
                include_patterns_at_boundaries: bool = True) -> NDArray[np.bool_]:
    '''Performs the hit-or-miss transform (pattern finding) on a BINARY image `im` (boolean array), 
    using a structuring element `se` (MASKED BOOLEAN array, take note!) that is centered at `center`.\n
    `include_patterns_at_boundaries` should be self-explanatory.'''
    if se[center] is ma.masked:
        raise ValueError("The center pixel of the structuring element should not be masked!",
                         "Structuring element: ", se,
                         "Center: ", center, sep="\n")
    se, center = _reduce_se(se, center)
    r_0, c_0 = center
    se_H, se_W = se.shape
    H, W = im.shape

    #pad with a border whose color depends on `include_patterns_at_boundaries`
    b = max(r_0, se_H-r_0-1, c_0, se_W-c_0-1) #border width
    im_padded = None
    if include_patterns_at_boundaries:
        im_padded = _utils._add_border(im, b, b, "black" if se[center] else "white")
    else:
        im_padded = _utils._add_border(im, b, b, "white" if se[center] else "black")
    
    return np.logical_and.reduce([im_padded[b+(r-r_0) : b+H+(r-r_0), b+(c-c_0) : b+W+(c-c_0)] 
                                  if se[r, c] 
                                  else ~im_padded[b+(r-r_0) : b+H+(r-r_0), b+(c-c_0) : b+W+(c-c_0)] 
                                  for r, c in itertools.product(range(se_H), range(se_W)) 
                                  if se[r, c] is not ma.masked])

def thinning(im: NDArray[np.bool_], se: ma.MaskedArray, center: Tuple[int, int],
             remove_patterns_at_boundaries: bool = True) -> NDArray[np.bool_]:
    '''Performs the thinning operation on a BINARY image `im` (boolean array), 
    based on a pattern described by the structuring element `se` (MASKED BOOLEAN array, take note!) 
    that is centered at `center`. (Hint, the pattern should have a `True` at its center.)\n
    `remove_patterns_at_boundaries` should be self-explanatory.'''
    return np.logical_and(im, ~hit_or_miss(im, se, center, remove_patterns_at_boundaries))

def thickening(im: NDArray[np.bool_], se: ma.MaskedArray, center: Tuple[int, int]) -> NDArray[np.bool_]:
    '''Performs the thickening operation on a BINARY image `im` (boolean array), 
    based on a pattern described by the structuring element `se` (MASKED BOOLEAN array, take note!) 
    that is centered at `center`. \n
    NOTE 2: This pattern should have a `False` at the center!!)\n
    NOTE 3: This operation does not add the pattern to the foreground if it occurs at the edge.'''
    return np.logical_or(im, hit_or_miss(im, se, center, False))



#===========ADDDITIONAL MORPHOLOGICAL OPERATIONS AND APPLICATIONS THEREOF=====================
def detect_edges_b(im: NDArray[np.bool_], method: str = "dilation") -> NDArray[np.bool_]:
    '''Detects the edges of a binary image either through dilation and subtraction or erosion and subtraction.
    The edges in the edge map returned are 8-connected.'''
    se = np.array([[0, 1, 0],
                   [1, 1, 1],
                   [0, 1, 0]], dtype=np.bool_)
    center = (1, 1)
    if method == "dilation":
        return np.logical_and(dilate_b(im, se, center), ~im)
    elif method == "erosion":
        return np.logical_and(im, ~erode_b(im, se, center))
    else:
        raise ValueError("Invalid choice of method: ", method)


def fill_region_b(im: NDArray[np.bool_], point: Tuple[int, int]) -> NDArray[np.bool_]:
    '''Given a (closed) boundary of a shape as a binary image, and a point within this enclosed region, returns a binary image with the region filled.'''
    # create a new image with just that point
    src = np.zeros_like(im)
    src[point] = 1

    # prepare a cross structuring element
    se = np.array([[0, 1, 0],
                   [1, 1, 1],
                   [0, 1, 0]], dtype=np.bool_)
    center = (1, 1)

    while True:
        # conditionally dilate
        dest = np.logical_and(dilate_b(src, se, center), ~im)
        # check if this dilation has produced no change.
        if np.all(src == dest):
            break
        src = dest
    return np.logical_or(dest, im)


# Preparing our eight patterns for pruning.
_p1 = ma.array([[0, 0, 0],
                [1, 1, 0],
                [0, 0, 0],],
                dtype=np.bool_,
                mask=np.array([[1, 0, 0],
                                [0, 0, 0],
                                [1, 0, 0]], dtype=np.bool_))
_p5 = ma.array([[1, 0, 0],
                [0, 1, 0],
                [0, 0, 0]],
                dtype=np.bool_) #nomask
_pi = [np.rot90(_p1, i) for i in range(4)]
_pi.extend(np.rot90(_p5, i) for i in range(4))
_pi_center = (1, 1)

def prune(im: NDArray[np.bool_], times: int = 1, grow_back: bool = True) -> NDArray[np.bool_]:
    '''Given a BINARY iamge `im`, prunes all *foreground* branches by n pixels (default is 1). \n
    If a branch end is at the image boundary, we consider the
    branch to continue off the image and will not prune that end.'''
    # Refer to wikipedia.
    # remove the ends `times` many times.
    x1 = functools.reduce(lambda x, y: thinning(x, y, _pi_center, False), 
                          itertools.chain.from_iterable(itertools.repeat(_pi, times)), 
                          im)
    
    if not grow_back:
        return x1

    # identify where the branches end now
    x2 = np.logical_or.reduce([hit_or_miss(x1, b, _pi_center, False) for b in _pi])

    # redilate those ends, but conditionally -- only where the original image used to be.
    h = np.ones((3, 3), dtype=np.bool_)
    x3 = np.logical_and(functools.reduce(lambda x, y: dilate_b(x, y, _pi_center), 
                                         itertools.repeat(h, times), 
                                         x2), 
                        im)
    
    # combine the result.
    x4 = np.logical_or(x1, x3)
    return x4


# The 8 filters for the convex hull (thickening).
_c1 = ma.array([[1, 1, 0],
                [1, 0, 0],
                [1, 0, 0]],
               dtype=np.bool_,
               mask=np.array([[0, 0, 1],
                              [0, 0, 1],
                              [0, 1, 0]], dtype=np.bool_))
_c5 = ma.array([[1, 1, 1],
                [1, 0, 0],
                [0, 0, 0]],
               dtype=np.bool_,
               mask=np.array([[0, 0, 0],
                              [0, 0, 1],
                              [1, 1, 0]], dtype=np.bool_))
_ci = [np.rot90(_c1, i) for i in range(4)]
_ci.extend(np.rot90(_c5, i) for i in range(4))
_ci_center = (1, 1)

def convex_hull(im: NDArray[np.bool_]) -> NDArray[np.bool_]:
    '''Given a BINARY image `im`, finds the 45-degree approximate convex hull of the shapes in the image.
    Note: this basic implementation is not the most efficient.'''
    src = im
    while True:
        # Thicken using all of the 8 filters.
        dest = functools.reduce(lambda x, y: thickening(x, y, _ci_center), _ci, src)
        # Check if the image converges. (For this cycle, the starting image equals the resulting image.)
        if np.all(dest == src):
            break
        src = dest
    return dest


# Preparing our eight patterns for skeletonization by thinning.
_s1 = ma.array([[1, 1, 1],
                [0, 1, 0],
                [0, 0, 0]],
                dtype=np.bool_,
                mask= np.array([[0, 0, 0],
                                [1, 0, 1],
                                [0, 0, 0]], dtype=np.bool_))
_s5 = ma.array([[1, 1, 0],
                [1, 1, 0],
                [0, 0, 0]],
                dtype=np.bool_,
                mask= np.array([[0, 0, 1],
                                [0, 0, 0],
                                [1, 0, 0]], dtype=np.bool_))
_si = [np.rot90(_s1, i) for i in range(4)]
_si.extend(np.rot90(_s5, i) for i in range(4))
_si_center = (1, 1)

def skeletonize(im: NDArray[np.bool_], objs_end_at_boundaries: bool = True) -> NDArray[np.bool_]:
    '''Given a BINARY image `im`, finds the morphological skeleton(s) of the foreground objects.\n
    About `objs_end_at_boundaries`, usually, this is True, but for certain applications, 
    such as skeletonizing the background for SKIZ, the objects (background) 
    extend far beyond the boundaries of the image.'''
    src = im
    while True:
        # apply all 8 filters
        dest = functools.reduce(lambda x, y: thinning(x, y, _si_center, objs_end_at_boundaries), _si, src)
        # check if image has converged.
        if np.all(dest == src):
            break
        src = dest
    # return the converged image.
    return dest


def medial_axis_transform(im: NDArray[np.bool_]) -> NDArray[np.int64]:
    '''Given a BINARY image `im`, finds the medial axis transform (skeleton + the distances to the boundaries + 1), which is returned as an array of integers.'''
    ## We use the discrete version of Lantuejoul's formula (1978)
    b = np.array([[0, 1, 0],
                  [1, 1, 1],
                  [0, 1, 0]], dtype=np.bool_)
    center = (1, 1)
    y = im
    i = 0
    res = np.zeros_like(im, dtype = np.int64)
    while True:
        s_i = np.logical_and(y, ~opening_b(y, b, center))
        if ~np.any(s_i):
            break
        res += s_i.astype(np.int64) * (i + 1)
        y = erode_b(y, b, center)
        i += 1
    return res


def MAT_inv(mat: NDArray[np.int64]) -> NDArray[np.bool_]:
    '''Given the medial axis transform `mat` of a binary image, recovers the original binary image.'''
    b = np.array([[0, 1, 0],
                  [1, 1, 1],
                  [0, 1, 0]], dtype=np.bool_)
    center = (1, 1)
    res = np.zeros_like(mat, dtype=np.bool_)
    for i in range(np.max(mat)):
        s_i = mat == i + 1
        _ = functools.reduce(lambda x, y: dilate_b(x, y, center), itertools.repeat(b, i), s_i)
        np.logical_or(res, _, out=res)
    return res


def skiz(im: NDArray[np.bool_], bg_extends_beyond_bounds: bool = True) -> NDArray[np.bool_]:
    '''Given a BINARY image `im`, finds its skeleton by influence zone (SKIZ) / medial axes of its background/ Voronoi diagram. The boundaries are drawn such that all points within the boundary are closer to the object in question.\n
    In the image returned, the boundaries are the foreground, not the demarcated regions.'''
    # skeletonize the background (make it the foreground and then skeletonize)
    _ = skeletonize(~im, objs_end_at_boundaries = not bg_extends_beyond_bounds)

    # prune said skeleton till convergence
    src = _
    while True:
        dest = prune(src, grow_back=False)
        if np.all(dest == src):
            break
        src = dest
    return dest

#===========TESTING============================

def __test_reduce_se_b():
    se = np.zeros((5, 6), dtype=np.bool_)
    se[[1,2], [1,2]] = 1
    center = (2, 2)
    se1, center1 = _reduce_se(se, center)
    assert(np.all(np.equal(se1, np.array([[1, 0], [0, 1]], dtype=np.bool_))))
    assert(center1[0] == 1 and center1[1] == 1)

    se_mask = np.ones((5, 6), dtype=np.bool_)
    se_mask[[1,2], [1,2]] = 0
    se = ma.array(np.zeros((5,6), dtype=np.int64), mask=se_mask)
    center = (2, 2)
    se1, center1 = _reduce_se(se, center)
    exp = ma.array(
            data=[[0, 0],
                    [0, 0]],
            mask=[[False,  True],
                    [ True, False]],
            fill_value=999999)
    assert(np.all(exp == se1))
    assert(center1[0] == 1 and center1[1] == 1)


def __test_dilate_b():
    im1 = np.zeros((5, 5), dtype=np.bool_)
    im1[1:4, 1:4] = 1
    se1 = np.ones((2, 2), dtype=np.bool_)
    se1[0, 1] = 0
    center1 = (1, 0)
    exp = np.array([[False,  True,  True,  True, False],
       [False,  True,  True,  True,  True],
       [False,  True,  True,  True,  True],
       [False,  True,  True,  True,  True],
       [False, False, False, False, False]])
    assert(np.all(exp == dilate_b(im1, se1, center1)))

def __test_erode_b():
    im1 = np.zeros((5, 5), dtype=np.bool_)
    im1[1:4, 1:4] = 1
    se1 = np.ones((2, 2), dtype=np.bool_)
    se1[0, 1] = 0
    center1 = (1, 0)
    exp = np.array([[False, False, False, False, False],
       [False, False, False, False, False],
       [False,  True,  True, False, False],
       [False,  True,  True, False, False],
       [False, False, False, False, False]])
    assert(np.all(exp == erode_b(im1, se1, center1)))

def __test_opening_b():
    im1 = np.zeros((5, 5), dtype=np.bool_)
    im1[1:4, 1:4] = 1
    se1 = np.ones((2, 2), dtype=np.bool_)
    se1[0, 1] = 0
    center1 = (1, 0)
    exp = np.array([[False, False, False, False, False],
       [False, True, True, False, False],
       [False,  True,  True, True, False],
       [False,  True,  True, True, False],
       [False, False, False, False, False]])
    assert(np.all(exp == opening_b(im1, se1, center1)))

    im = np.array([[  0,   0,   1,   0,   0],
                   [  1,   1,   0,   0,   0],
                   [  1,   1,   1,   0,   1],
                   [  1,   1,   0,   0,   0],
                   [  0,   0,   0,   0,   0]], dtype=np.bool_)
    se = np.ones((1, 2), dtype=np.bool_)
    center = (0, 0)
    obs = opening_b(im, se, center)
    exp = np.array([[  0,   0,   0,   0,   0],
                    [  1,   1,   0,   0,   0],
                    [  1,   1,   1,   0,   0],
                    [  1,   1,   0,   0,   0],
                    [  0,   0,   0,   0,   0]], dtype=np.bool_)
    assert(np.all(exp == obs))

def __test_closing_b():
    im1 = np.zeros((5, 5), dtype=np.bool_)
    im1[1:4, 1:4] = 1
    im1[1, 2] = 0
    se1 = np.ones((1, 2), dtype=np.bool_)
    center1 = (0, 0)
    exp = np.array([[False, False, False, False, False],
       [False, True, True, True, False],
       [False,  True,  True, True, False],
       [False,  True,  True, True, False],
       [False, False, False, False, False]])
    obs = closing_b(im1, se1, center1)
    assert(np.all(exp == obs))

    im = np.array([[  1,   1,   1,   1,   1],
                   [  1,   0,   0,   1,   0],
                   [  1,   0,   0,   1,   0],
                   [  1,   1,   1,   0,   1],
                   [  0,   0,   0,   1,   0]], dtype=np.bool_)
    se = np.array([[1, 0],
                   [1, 1]], dtype=np.bool_)
    center = (1, 0)
    obs = closing_b(im, se, center)
    exp = np.array([[  1,   1,   1,   1,   1],
                    [  1,   0,   0,   1,   0],
                    [  1,   1,   0,   1,   0],
                    [  1,   1,   1,   1,   1],
                    [  0,   0,   0,   1,   0]], dtype=np.bool_)
    assert(np.all(exp == obs))



def __test_dilate_g():
    im1 = np.zeros((5, 5), dtype=np.int64)
    im1[1:4, 1:4] = 255
    se_mask = np.zeros((2, 2), dtype=np.bool_)
    se_mask[0, 1] = 1
    se1 = ma.array(np.zeros((2, 2), dtype=np.int64), mask=se_mask)
    center1 = (1, 0)
    exp = np.array([[  0, 255, 255, 255,   0],
       [  0, 255, 255, 255, 255],
       [  0, 255, 255, 255, 255],
       [  0, 255, 255, 255, 255],
       [  0,   0,   0,   0,   0]])
    assert(np.all(np.equal(exp, dilate_g(im1, se1, center1))))

    im2 = np.zeros((5, 5), dtype=np.int64)
    im2[1:4, 1:4] = 200
    se_mask_2 = np.zeros((2, 2), dtype=np.bool_)
    se_mask_2[0, 1] = 1
    se2 = ma.array(np.zeros((2, 2), dtype=np.int64), mask=se_mask_2)
    se2[0, 0] = 1
    center2 = (1, 0)
    exp = np.array([[  1, 201, 201, 201,   1],
       [  1, 201, 201, 201, 200],
       [  1, 201, 201, 201, 200],
       [  1, 200, 200, 200, 200],
       [  1,   1,   1,   1,   1]])
    assert(np.all(np.equal(exp, dilate_g(im2, se2, center2))))

def __test_erode_g():
    im = np.array([[  0,   0,   0,   0,   0],
                   [  0, 200,   0, 200, 200],
                   [  0, 200,   0, 200, 200],
                   [  0, 200, 200, 200, 200],
                   [  0,   0,   0,   0,   0]])
    msk = np.array([[1, 1, 1],
                    [1, 0, 0]], dtype=np.bool_)
    se = ma.array(np.ones((2, 3), dtype=np.int64), mask = msk)
    center = (1, 1)
    obs = erode_g(im, se, center)
    exp = np.array([[ -1,  -1,  -1,  -1,  -1],
                    [ -1,  -1,  -1, 199,  -1],
                    [ -1,  -1,  -1, 199,  -1],
                    [ -1, 199, 199, 199,  -1],
                    [ -1,  -1,  -1,  -1,  -1]])
    assert(np.all(exp == obs))

def __test_opening_g():
    im = np.array([[  0,   0,   0,   0,   0],
                   [100, 100, 100,  50,   0],
                   [100, 200, 100,  50,  50],
                   [100, 100, 100,  50,   0],
                   [  0,   0,   0,   0,   0]])
    msk = np.array([[1, 1, 1],
                    [0, 0, 0]], dtype=np.bool_)
    se = ma.array(np.ones((2, 3), dtype=np.int64), mask = msk)
    center = (1, 1)
    obs = opening_g(im, se, center)
    exp = np.array([[  0,   0,   0,   0,   0],
                    [100, 100, 100,  50,   0],
                    [100, 100, 100,  50,  50],
                    [100, 100, 100,  50,   0],
                    [  0,   0,   0,   0,   0]])
    assert(np.all(exp == obs))

def __test_closing_g():
    im = np.array([[  0,   0,   0,   0,   0],
                   [100, 100, 100, 100, 200],
                   [100,  50,  50, 100, 200],
                   [100, 100, 100, 100, 200],
                   [  0,   0,   0,   0,   0]])
    msk = np.array([[1, 1, 1],
                    [0, 0, 0]], dtype=np.bool_)
    se = ma.array(np.ones((2, 3), dtype=np.int64), mask = msk)
    center = (1, 1)
    obs = closing_g(im, se, center)
    exp = np.array([[  0,   0,   0,   0,   0],
                    [100, 100, 100, 100, 200],
                    [100, 100, 100, 100, 200],
                    [100, 100, 100, 100, 200],
                    [  0,   0,   0,   0,   0]])
    assert(np.all(exp == obs))

def __test_hit_or_miss():
    corner = ma.array([ [0, 1, 0],
                        [1, 1, 0],
                        [0, 0, 0]],
                        dtype=np.bool_,
                        mask= np.array([[1, 0, 1],
                                        [0, 0, 0],
                                        [1, 0, 0]], dtype=np.bool_))
    im = np.array([ [1, 1, 1, 1, 0],
                    [1, 1, 1, 1, 0],
                    [1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]], dtype=np.bool_)
    obs = np.logical_or.reduce([hit_or_miss(im, np.rot90(corner, i), (1, 1)) for i in range(4)])
    exp = np.array([[1, 0, 0, 1, 0],
                    [0, 0, 0, 1, 0],
                    [1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]], dtype=np.bool_)
    assert(np.all(obs == exp))
    obs = np.logical_or.reduce([hit_or_miss(im, np.rot90(corner, i), (1, 1), False) for i in range(4)])
    exp = np.array([[0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                    [0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]], dtype=np.bool_)
    assert(np.all(obs == exp))

def __test_prune():
    im = np.array([ [0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 1, 0],
                    [0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 0, 0]], dtype=np.bool_)
    obs = prune(im, 1, False)
    exp= np.array([ [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 0, 0],
                    [0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0]], dtype=np.bool_)
    assert(np.all(obs == exp))

    obs = prune(im, 2, False)
    exp= np.array([ [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0]], dtype=np.bool_)
    assert(np.all(obs == exp))

    obs = prune(im, 3, False)
    exp= np.array([ [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0]], dtype=np.bool_)
    assert(np.all(obs == exp))

    im = np.array([ [0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 0, 0],
                    [0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 0, 0]], dtype=np.bool_)
    obs = prune(im, 4, grow_back=True)
    exp= np.array([ [0, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 0, 0],
                    [0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0]], dtype=np.bool_)
    assert(np.all(obs == exp))


def __test_detect_edges_b():
    im1 = np.zeros((5, 5), dtype=np.bool_)
    im1[1:4, 1:4] = 1
    obs = detect_edges_b(im1)
    exp = np.array([[False,  True,  True,  True, False],
                    [ True, False, False, False,  True],
                    [ True, False, False, False,  True],
                    [ True, False, False, False,  True],
                    [False,  True,  True,  True, False]])
    assert(np.all(exp == obs))

    im2 = np.zeros((5, 5), dtype=np.bool_)
    im2[[1, 2, 2, 2, 3], [2, 1, 2, 3, 2]] = 1
    obs = detect_edges_b(im2, "erosion")
    exp = np.array([[False, False, False, False, False],
                    [False, False,  True, False, False],
                    [False,  True, False,  True, False],
                    [False, False,  True, False, False],
                    [False, False, False, False, False]])
    assert(np.all(exp == obs))

def __test_fill_region_b():
    im  = np.array([[False,  True,  True,  True, False],
                    [ True, False,  True, False,  True],
                    [ True, False, False,  True,  True],
                    [ True, False, False, False,  True],
                    [False,  True,  True,  True, False]])
    obs = fill_region_b(im, (2, 1))
    exp = np.array([[False,  True,  True,  True, False],
                    [ True,  True,  True, False,  True],
                    [ True,  True,  True,  True,  True],
                    [ True,  True,  True,  True,  True],
                    [False,  True,  True,  True, False]])
    assert(np.all(exp == obs))

#================EXERCISES===================
def __prepare_images():
    img_dict = {}

    def open_convert_asarray(file_name, as_mode):
        with resources.open_binary("my_img_lib", "resources", file_name) as fle:
            im = Image.open(fle).convert(as_mode)
            res = np.asarray(im)
            im.close()
        return res
    
    img_dict["wdg2"] = ~open_convert_asarray("wdg2.gif", "1")
    img_dict["blb1"] = open_convert_asarray("blb1.gif", "L")
    img_dict["mon1"] = open_convert_asarray("mon1thr1.gif", "1")    
    img_dict["cel4"] = open_convert_asarray("cel4thr3.gif", "1")
    img_dict["pcb2"] = open_convert_asarray("pcb2.gif", "1")
    img_dict["shu2"] = open_convert_asarray("shu2.gif", "1")
    img_dict["txt3"] = open_convert_asarray("txt3crp1.gif", "L") < 180
    img_dict["art8"] = open_convert_asarray("art8.gif", "1")
    img_dict["art5"] = open_convert_asarray("art5.gif", "1")
    img_dict["phn1"] = open_convert_asarray("phn1.gif", "L") < 100
    img_dict["fgpt"] = open_convert_asarray("fingerprint.jpg", "L")

    return img_dict

def __dilation_erosion_exercises(img_dict):
    ## DILATION
    se = np.ones((5, 5), dtype=np.bool_)
    se[[0, 0, 4, 4], [0, 4, 0, 4]] = 0
    center = (2, 2)
    # we apply this 5x5 filter two times to approximate a 9x9 disc filter
    Image.fromarray(img_dict["wdg2"]).show()
    _ = functools.reduce(lambda x, y: dilate_b(x, y, center), itertools.repeat(se, 2), img_dict["wdg2"])
    Image.fromarray(_).show()

    se = ma.array(np.zeros((3, 3), dtype=np.int64))
    center = (1, 1)
    Image.fromarray(img_dict["blb1"]).show()
    _ = functools.reduce(lambda x, y: dilate_g(x, y, center), itertools.repeat(se, 2), img_dict["blb1"])
    _ = _.astype(np.uint8)
    Image.fromarray(_).show()

    # using dilation to detect edges
    Image.fromarray(img_dict["wdg2"]).show()
    Image.fromarray(detect_edges_b(img_dict["wdg2"])).show()
    
    ##EROSION
    Image.fromarray(img_dict["wdg2"]).show()
    Image.fromarray(detect_edges_b(img_dict["wdg2"], method="erosion")).show()

    # we apply the 5x5 fat cross filter four times to approximate a 17x17 disc filter
    Image.fromarray(img_dict["mon1"]).show()
    _ = functools.reduce(lambda x, y: erode_b(x, y, center), itertools.repeat(se, 4), img_dict["mon1"])
    Image.fromarray(_).show()


def __opening_closing_exercises(img_dict):
    # note to self: please remember that opening and closing are idempotent and you can't directly approximate them with smaller filters like you can with erosion and dilation.

    # using opening to select only the small cells from cel4thr3.gif
    def create_se(IMG_SIZE):
        CENTER = IMG_SIZE // 2
        DISC_R = CENTER + 0.5 #same value but a little more
        x = np.tile(np.arange(IMG_SIZE).reshape((-1, 1)), (1, IMG_SIZE))
        y = x.T
        return (x - CENTER)**2 + (y - CENTER)**2 <= DISC_R**2, (CENTER, CENTER) 
    Image.fromarray(img_dict["cel4"]).show()
    large_cells_only = opening_b(img_dict["cel4"], *create_se(11))
    large_and_small = opening_b(img_dict["cel4"], *create_se(7))
    small_only = opening_b(np.logical_and(large_and_small, ~large_cells_only), *create_se(7))
    Image.fromarray(small_only).show()

    # This works great for this image, but still, we need to manually adjust the filters based on the image. That's why we need ML.

    ##CLOSING
    #Remove the lines from the pcb. The circles are somewhat degrade, but this is the best I can do.
    se = np.array([[1, 0, 1],
                   [1, 1, 1],
                   [0, 1, 0]], dtype=np.bool_)
    center = (1, 1)
    Image.fromarray(closing_b(img_dict["pcb2"], se, center)).show()
    
    #Remove the circles from the pcb.
    se1= ma.array([[0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 1, 0, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]], 
                   dtype=np.bool_,
                   mask=np.array([[0, 0, 0, 0, 0],
                                  [0, 1, 1, 1, 0],
                                  [0, 1, 0, 1, 0],
                                  [0, 1, 1, 1, 0],
                                  [0, 0, 0, 0, 0]], dtype=np.bool_))
    se2 = np.ones((3, 3), np.bool_)
    _ = hit_or_miss(img_dict["pcb2"], se1, (2, 2))
    _ = functools.reduce(lambda x, y: dilate_b(x, y, (1, 1)), itertools.repeat(se2, 4), _)
    Image.fromarray(np.logical_or(img_dict["pcb2"], _)).show()
    
    # Removing some of the diagonal lines from shu2
    se3= np.array([[0, 0, 0, 0, 0],
                   [0, 0, 0, 1, 0],
                   [0, 0, 1, 0, 0],
                   [0, 1, 0, 0, 0],
                   [1, 0, 0, 0, 0]], dtype=np.bool_)
    Image.fromarray(opening_b(img_dict["shu2"], se3, (2, 2))).show()

def __thick_thin_skeleton_exercises(img_dict):
    # thin the sobel output (skeletonize it)
    from my_img_lib import edges
    mag, _  = edges.sobel(img_dict["blb1"])
    edge_map = mag / mag.max() * 255 > 60
    thinned = skeletonize(edge_map)
    pruned = prune(thinned, 5, True)
    Image.fromarray(pruned).show()
    Image.fromarray(pruned).show()
    
    # skeletonize a handwritten japanese character
    Image.fromarray(img_dict["txt3"]).show()
    dilated = functools.reduce(lambda x, y: dilate_b(x, y, (1, 1)), itertools.repeat(np.ones((3, 3), dtype=np.bool_), 3), img_dict["txt3"])
    _ = skeletonize(dilated)
    _ = prune(_, 10, False)
    Image.fromarray(_).show()

    # convex hull and skiz
    Image.fromarray(img_dict["art8"]).show()
    Image.fromarray(convex_hull(img_dict["art8"])).show()
    Image.fromarray(skiz(img_dict["art8"])).show()
    
    # skeletonization and medial axis transform of a box and of a widget. 
    # We also recover the original images from the MATs, showing that the MAT is a complete shape descriptor.
    for strng in ["art5", "wdg2"]:
        arr = img_dict[strng]
        Image.fromarray(arr).show()
        Image.fromarray(skeletonize(arr)).show()
        x = medial_axis_transform(arr)
        _ = np.round(x / x.max() * 255).astype(np.uint8)
        Image.fromarray(_).show()
        Image.fromarray(MAT_inv(x)).show()

    # Skeletonizing a real-world image: a phone receiver
    arr = img_dict["phn1"]
    times = 4
    sze = 1 + 4 * times
    center = (sze//2, sze//2)
    se = np.zeros((sze, sze), dtype=np.bool_)
    se[center] = 1
    mini = np.ones((5, 5), dtype=np.bool_)
    mini[[0, 0, 4, 4], [0, 4, 0, 4]] = 0
    # dilate se by mini times many times
    se = functools.reduce(lambda x, y: dilate_b(x, y, (2, 2)), itertools.repeat(mini, times), se)
    _ = closing_b(arr, se, center)
    _ = skeletonize(_)
    Image.fromarray(_).show()

    # Fingerprint analysis. Wow! We will threshold and skeletonize a fingerprint as aa demonstration of preprocessing.
    # apply automatic thresholding, making sure the fingerprint is the foreground
    arr = img_dict["fgpt"]
    thresh = _utils._otsu(arr)
    arr = arr < 235
    # skeletonize (the background)
    Image.fromarray(skiz(arr, bg_extends_beyond_bounds=False)).show()


def __main():
    __test_reduce_se_b()

    __test_dilate_b()
    __test_erode_b()
    __test_opening_b()
    __test_closing_b()

    __test_dilate_g()
    __test_erode_g()
    __test_opening_g()
    __test_closing_g()

    __test_hit_or_miss()
    __test_prune()

    __test_detect_edges_b()
    __test_fill_region_b()
    print("passed tests!")

    #img_dict = __prepare_images()
    #__dilation_erosion_exercises(img_dict)
    #__opening_closing_exercises(img_dict)
    #__thick_thin_skeleton_exercises(img_dict)

if __name__ == "__main__":
    __main()