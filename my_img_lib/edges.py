'''
From Chapter 6  - Edge Operators - Principles of Digital Image Processing: Fundamental Techniques
'''
from importlib import resources
from typing import Tuple
from collections import deque
import itertools

import numpy as np
import matplotlib.pyplot as plt #For DEBUG only
from PIL import Image

from my_img_lib import filt

def sobel(src: np.ndarray, border_type: str = "replicate") -> Tuple[np.ndarray, np.ndarray]:
    '''
    Returns the magnitude (mag) and direction (dire) in radians of the gradients, as determined by the x- and y-partials estimated by the 3x3 Sobel filters.
    '''
    # applying x and y sobel filters
    deriv = np.array([1, 0, -1]).reshape((1, -1))
    smoothing = np.array([1, 2, 1]).reshape((-1, 1))
    tmp = filt._linear_filt(src, deriv, border_type)
    dx = filt._linear_filt(tmp, smoothing, border_type)
    tmp = filt._linear_filt(src, deriv.T, border_type) 
    dy = filt._linear_filt(tmp, smoothing.T, border_type)

    # scaling. abs(sum(filter)) = 8
    dx = dx / 8
    dy = dy / 8

    #finding mag and dire
    mag = np.sqrt(dx ** 2 + dy ** 2)
    dire = np.arctan2(dy, dx)
    return mag, dire  #TODO: find a way to display the direction.

#TODO: make the compass filters when the module loads, not when the compass function is called
def compass(src: np.ndarray, filt_type = "sobel", border_type: str = "replicate") -> Tuple[np.ndarray, np.ndarray]:
    '''
    Applies the compass edge detectors to the `src`
    '''
    # GOAL: create the sets of compass filters
    # TECHNIQUE: rotated[mask] to create a set of filters that are rotations of their predecessors.
    # angle_list is parallel to each list in filt_list_dict
    # proto_dict and filt_list_dict have the same keys (filter names)
    # each prototype in proto_dict consists of a center value C and 8 values (indexed 0 to 7) that will wrap around it, ie
    #                                   3 2 1
    #                                   4 C 0
    #                                   5 6 7
    angle_list = [0.0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, -3*np.pi/4, -np.pi/2, -np.pi/4] # range is (-pi, pi]
    proto_dict = {"sobel":      (0, np.array([2, 1, 0, -1, -2, -1, 0, 1])),
                  "kirsch":     (0, np.array([5, 5, -3, -3, -3, -3, -3, 5])),
                  "robinson":   (0, np.array([1, 1, 0, -1, -1, -1, 0, 1])),
                  "prewitt":    (2, np.array([1, 1, 1, -1, -1, -1, 1, 1]))      } #center is 2 not 0
    mask = np.array([[3, 2, 1],
                     [4, 0, 0],
                     [5, 6, 7]])
    filt_list_dict = {}
    # INTERLUDE: some checking of parameters:
    try:
        proto_dict[filt_type]
    except KeyError:
        raise ValueError("Unsupported filter type: " + filt_type)
    # END INTERLUDE
    for name, (center, wrap) in proto_dict.items():
        filt_list_dict[name] = [None] * 8
        for i in range(8):
            rotated_wrap = np.roll(wrap, i)                  # rotates the coefficients
            filt_list_dict[name][i] = rotated_wrap[mask]     # assembles the coefficients into a matrix
            filt_list_dict[name][i][1, 1] = center
    #TESTING
    # for name, filt_list in filt_list_dict.items():
    #     print(name)
    #     for angle, filt in zip(angle_list, filt_list):
    #         print(angle)
    #         print(filt)

    # responses of all 8 filters, stored in res_block as [filter, row, column]
    res_tup = tuple(filt._linear_filt(src, 
                                      np.rot90(f, 2), 
                                      border_type) # because we're doing linear "correlation" instead of convolution 
                    for f in filt_list_dict[filt_type])
    res_block = np.stack(res_tup, 0)

    # magnitude is the maximum response from all 8 filters
    mag = np.max(res_block, 0)

    # angle is the angle of the filter with the maximum response
    angle_arr = np.array(angle_list)
    dire = angle_arr[np.argmax(res_block, 0)]

    return mag, dire #TODO: find a way to display the direction.


def zero_crossing(src: np.ndarray, border_type: str = "replicate") -> np.ndarray:
    '''
    Applies the Zero Crossing Edge Detector (based on second derivatives):
        Applies a LoG filter, and then selects the pixels with positive values that have a negative neighbor (implies a zero crossing between them), and the pixels that are zero but have both positive and negative neighbors
    '''
    # laplacian of gaussian
    res = filt._LoG_filt(src, border_type)

    # identifies the positive pixels with negative neighbors and the zero pixels with both positive and negative neighbors
    res = np.logical_or(np.logical_and(res > 0, filt.min_filt(res, border_type) < 0), 
                        np.logical_and.reduce([res == 0, 
                                               filt.max_filt(res, border_type) > 0, 
                                               filt.min_filt(res, border_type) < 0]))
    return res.astype(np.uint8) * 180   #TODO: testing


def canny(src: np.ndarray, border_type: str = "replicate") -> np.ndarray:
    '''
    Applies the canny filter to the `src` image to get an edge map of intensity 180 (grayscale, out of 255).
    '''
    # 1. gaussian blur
    im_blurred = filt._gaussian_filt(src, 2.0, border_type)

    # 2. sobel filters, obtain the magnitude, and direction
    mag, dire = sobel(im_blurred, border_type)
    
    # 3. non maximum suppression (edge thinning): suppress edge pixels that are not local maximum in the gradient direction
    #TODO: make this more efficient
    thinned_edges = np.copy(mag)
    dire = np.round(dire * 4 / np.pi) # now it ranges from -4 to 4 by whole numbers
    H, W = mag.shape
    mag_padded = np.zeros((H + 2, W + 2))
    mag_padded[1:H+1, 1:W+1] = mag
    for h in range(1, H+1): #1 to H
        for w in range(1, W+1): # 1 to W
            current = mag_padded[h, w]
            nhood = None
            angle = dire[h-1, w-1]
            if angle == 0 or angle == 4 or angle == -4:
                nhood = [mag_padded[h, w], mag_padded[h, w+1], mag_padded[h, w-1]]
            elif angle == 1 or angle == -3:
                nhood = [mag_padded[h, w], mag_padded[h-1, w+1], mag_padded[h+1, w-1]]
            elif angle == 2 or angle == -2:
                nhood = [mag_padded[h, w], mag_padded[h-1, w], mag_padded[h+1, w]]
            elif angle == 3 or angle == -1:
                nhood = [mag_padded[h, w], mag_padded[h-1, w-1], mag_padded[h+1, w+1]]
            if current != max(nhood):
                thinned_edges[h-1, w-1] = 0

    # 4. Double thresholding into strong, weak and nonedges
    # Otsu's method (credit: wikipedia)
    def intraclass_variance(img, thresh):
        return np.nansum([np.mean(cls_mask) * np.var(img, where=cls_mask) 
                          for cls_mask in [img < thresh, img >= thresh]])
    t_high = min(intraclass_variance(mag, thresh) 
                 for thresh in range(np.min(mag).astype(int)+1, 
                                     np.max(mag).astype(int)+1)) # histogram is left-skewed, so t_high is pretty low
    t_low = 1 #t_high * 0.5
    edge_map = (thinned_edges >= t_high).astype(np.uint8) + (thinned_edges >= t_low).astype(np.uint8) #edge_map has strong, weak and non edges take on the values 2, 1, 0 respectively
    
    """ #DEBUG
    # 2. Plot the histogram
    plt.hist(np.ravel(mag), bins=20, edgecolor='black', alpha=0.7, color='skyblue')

    # 3. Add labels and title
    plt.xlabel("Edge magnitude")
    plt.ylabel("Frequency")
    plt.title("Histogram of mag (unthinned)")

    # 4. Display the plot
    plt.grid(axis='y', alpha=0.75) # Add a grid for better readability
    plt.show()

    plt.hist(np.ravel(thinned_edges), bins=20, edgecolor='black', alpha=0.7, color='skyblue')

    # 3. Add labels and title
    plt.xlabel("Edge magnitude")
    plt.ylabel("Frequency")
    plt.title("Histogram of mag - THINNED EDGES")

    # 4. Display the plot
    plt.grid(axis='y', alpha=0.75) # Add a grid for better readability
    plt.show()
    print("t_high", t_high)
    Image.fromarray(edge_map*127).show() #DEBUG """
    
    # 5. Edge tracking by hysteresis (blob extraction): find a strong edge pixel to start with, spread its strongness to its edge neighbors. Once done with this blob, continue along the array to find the next unprocessed strong edge pixel. Once all done, suppress all pixels that are not strong edges.
    
        # pseudocode:
        # for each pixel in the im array:
        #     if pixel is a strong unprocessed array (val 2):
        #         set pixel value to 3 (processed, strong)
        #         add pixel coords to queue
        #         while the queue is not empty, pop a pixel coord from the queue, for each of its 8 neighbors, if it is a 1 or a 2, set it to 3, then add it to the queue.
        # (edge_map == 3).astype(np.uint8) * 180
    queue = deque() # use append() and popleft()
    H, W = edge_map.shape
    for h in range(H):  
        for w in range(W):
            if edge_map[h, w] == 2:
                edge_map[h, w] = 3
                queue.append((h, w))
                while len(queue) > 0:
                    r, c = queue.popleft()
                    for r1, c1 in itertools.product(range(r-1, r+2), range(c-1, c+2)):
                        if r1 >= 0 and r1 <= H-1 and c1 >= 0 and c1 <= W-1: #coords are in range
                            if edge_map[r1, c1] == 1 or edge_map[r1, c1] == 2:
                                edge_map[r1, c1] = 3
                                queue.append((r1, c1))
    return (edge_map == 3).astype(np.uint8) * 180


def unsharp(src: np.ndarray, amount: float, filt_type: str = "median", border_type: str = "replicate") -> np.ndarray:
    '''
    `amount` is the factor to multiply the mask by before adding it to the original image.
    typical values of `amount` range from 0.2 to 4.0.
    `filt_type` is to be one of the following: "laplacian" (which sharpens), "LoG" (sharpens as well), "median" (which unsharps), "gaussian" (unsharps as well)
    '''
    unsharp_dict = {"median": filt.median_filt, 
                    "gaussian": lambda src, border_type: filt._gaussian_filt(src, 2.0, border_type)}
    sharp_dict   = {"laplacian": lambda src, border_type: -filt._laplacian_filt(src, border_type), 
                    "LoG": lambda src, border_type: -filt._LoG_filt(src, 2.0, border_type)}
    try: 
        # M = I - H_smooth * I
        mask = src - unsharp_dict[filt_type](src, border_type) # mask contains the "sharp" elements
        # I' <- I + a M
        dest = src + amount * mask
    except KeyError:
        try:
            # M = I - H_smooth * I
            mask = sharp_dict[filt_type](src, border_type) # mask contains the "sharp" elements
            # I' <- I + a M
            dest = src + amount * mask
        except KeyError:
            raise ValueError("Unsupported filter type: " + filt_type)
    return dest 
    #TODO: testing
    #TODO: adaptive
    #TODO: read the webpage


#================== TESTING ===============================
def __test_sobel_xy(src):
    deriv = np.array([1, 0, -1]).reshape((1, -1))
    smoothing = np.array([1, 2, 1]).reshape((-1, 1))
    tmp = filt._linear_filt(src, deriv)
    dx = filt._linear_filt(tmp, smoothing)
    m = np.min(dx)
    M = np.max(dx)
    dx_scaled = (dx - m) / (M - m) * 255
    Image.fromarray(dx_scaled).show()

    tmp = filt._linear_filt(src, deriv.T)
    dy = filt._linear_filt(tmp, smoothing.T)
    m = np.min(dy)
    M = np.max(dy)
    dy_scaled = (dy - m) / (M - m) * 255
    Image.fromarray(dy_scaled).show()

def __test_edge_detector(detector, *im_arrs):
    for arr in im_arrs:
        output = detector(arr)
        mag, dire = None, None ##NOTE: use `dire is None` later.
        if isinstance(output, tuple): #asusmes is of length 2
            mag = output[0]
            dire = output[1]
        else:
            mag = output
        m = np.min(mag)
        M = np.max(mag)
        mag_scaled = None
        if M == m:
            mag_scaled = abs(mag)
        else:
            mag_scaled = (mag - m) / (M - m) * 255 # normalized
        Image.fromarray(mag_scaled).show()

def __test_compass_with_tiny_disc():
    # said tiny disc
    IMG_SIZE = 10
    CENTER = IMG_SIZE // 2
    DISC_R = 3
    x = np.tile(np.arange(IMG_SIZE).reshape((-1, 1)), (1, IMG_SIZE))
    y = x.T
    disc_arr = (x - CENTER)**2 + (y - CENTER)**2 < DISC_R**2
    disc_arr = disc_arr.astype(np.uint8) * 180
    disc_arr = filt.gaussian_filt(disc_arr, 2)

    mag, dire = compass(disc_arr)
    print("mag")
    print(mag)
    print("dire")
    print(np.round(dire, 2))

def __prototyping_for_zero_crossing():
    IMG_SIZE = 10
    CENTER = IMG_SIZE // 2
    DISC_R = 1
    x = np.tile(np.arange(IMG_SIZE).reshape((-1, 1)), (1, IMG_SIZE))
    y = x.T
    disc_arr = (x - CENTER)**2 + (y - CENTER)**2 <= DISC_R**2
    disc_arr = disc_arr.astype(np.uint8) * 180
    disc_arr = filt.gaussian_filt(disc_arr, 2)
    print(disc_arr)
    print(np.round(filt._laplacian_filt(disc_arr, 1)))
    print(np.round(filt._LoG_filt(disc_arr, 1), 2))

def __analysis_of_canny_problems():
    # our tiny disc
    IMG_SIZE = 10
    CENTER = IMG_SIZE // 2
    DISC_R = 3
    x = np.tile(np.arange(IMG_SIZE).reshape((-1, 1)), (1, IMG_SIZE))
    y = x.T
    disc_arr = (x - CENTER)**2 + (y - CENTER)**2 < DISC_R**2
    disc_arr = disc_arr.astype(np.uint8) * 180
    
    src = disc_arr
    border_type = "replicate"

    print("original disc\n", np.round(src, 2), sep="", end="\n\n")

    im_blurred = filt._gaussian_filt(src, 1.0, border_type)

    print("blurred\n", np.round(im_blurred, 1), sep="", end="\n\n")

    # 2. sobel filters, obtain the magnitude, and direction
    mag, dire = sobel(im_blurred, border_type)
    print("after blur and sobel: MAG\n", np.round(mag, 2), sep="", end="\n\n")
    print("after blur and sobel: DIR\n", np.round(dire, 2), sep="", end="\n\n")
    print("after blur and sobel: Angle codes\n", np.round(dire * 4 / np.pi).astype(int), sep="", end="\n\n")

    # 3. non maximum suppression (edge thinning): suppress edge pixels that are not local maximum in the gradient direction
    #TODO: make this more efficient
    thinned_edges = np.copy(mag)
    dire = np.round(dire * 4 / np.pi) # now it ranges from -4 to 4 by whole numbers
    H, W = mag.shape
    mag_padded = np.zeros((H + 2, W + 2))
    mag_padded[1:H+1, 1:W+1] = mag
    for h in range(1, H+1): #1 to H
        for w in range(1, W+1): # 1 to W
            current = mag_padded[h, w]
            nhood = None
            angle = dire[h-1, w-1]
            if angle == 0 or angle == 4 or angle == -4:
                nhood = [mag_padded[h, w], mag_padded[h, w+1], mag_padded[h, w-1]]
            elif angle == 1 or angle == -3:
                nhood = [mag_padded[h, w], mag_padded[h-1, w+1], mag_padded[h+1, w-1]]
            elif angle == 2 or angle == -2:
                nhood = [mag_padded[h, w], mag_padded[h-1, w], mag_padded[h+1, w]]
            elif angle == 3 or angle == -1:
                nhood = [mag_padded[h, w], mag_padded[h-1, w-1], mag_padded[h+1, w+1]]
            if current != max(nhood):
                thinned_edges[h-1, w-1] = 0
    print("after thinning:\n", np.round(thinned_edges, 2), sep="", end="\n\n")

def __main():
    with resources.open_binary("my_img_lib", "resources", "disc.png") as disc_file:
        disc_im = Image.open(disc_file)
        disc_arr = np.asarray(disc_im)
        disc_im.close()

    with resources.open_binary("my_img_lib", "resources", "boats.gif") as boats_file:
        boats_im = Image.open(boats_file)
        boats_arr = np.asarray(boats_im)
        boats_im.close()

    with resources.open_binary("my_img_lib", "resources", "gray_tiger.jpeg") as gt_file:
        gt_im = Image.open(gt_file).convert("L")
        gt_arr = np.asarray(gt_im)
        gt_im.close()
    
    with resources.open_binary("my_img_lib", "resources", "lizard.jpg") as lizard_file:
        lizard_im = Image.open(lizard_file)
        lizard_arr = np.asarray(lizard_im)
        lizard_im.close()
    
    # testing dx and dy
    #__test_sobel_xy(disc_arr)

    # testing sobel mag
    #__test_edge_detector(sobel, disc_arr, boats_arr, gt_arr)

    # testing compass mag and dir on tiny disc
    #__test_compass_with_tiny_disc()

    # testing compass mag
    #__test_edge_detector(lambda src: compass(src, "kirsch"), disc_arr, boats_arr, gt_arr)

    
    # testing canny filter
    #__test_edge_detector(canny, disc_arr, boats_arr, gt_arr, lizard_arr)
    __analysis_of_canny_problems()
    print("main completed.")

if __name__ == "__main__":
    __main()