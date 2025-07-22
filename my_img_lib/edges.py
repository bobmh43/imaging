'''
From Chapter 6  - Edge Operators - Principles of Digital Image Processing: Fundamental Techniques
'''
from importlib import resources
from typing import Tuple
from collections import deque
import itertools

import numpy as np
#import matplotlib.pyplot as plt #For DEBUG only
from PIL import Image

from my_img_lib import filt

def sobel(src: np.ndarray, border_type: str = "replicate") -> Tuple[np.ndarray, np.ndarray]:
    '''
    Returns the magnitude (mag) and direction (dire) in radians of the gradients, as determined by the x- and y-partials estimated by the 3x3 Sobel filters.
    '''
    # applying x and y sobel filters
    deriv = np.array([-1, 0, 1]).reshape((1, -1))
    smoothing = np.array([1, 2, 1]).reshape((-1, 1))
    tmp = filt._linear_filt(src, deriv, border_type)
    dx = filt._linear_filt(tmp, smoothing, border_type)
    tmp = filt._linear_filt(src, -deriv.T, border_type) # impt: without this negative sign, the angles would be wrong. You can check this.
    dy = filt._linear_filt(tmp, smoothing.T, border_type)

    # scaling. abs(sum(filter)) = 8
    dx = dx / 8
    dy = dy / 8

    #finding mag and dire
    mag = np.sqrt(dx ** 2 + dy ** 2)
    dire = np.arctan2(dy, dx)
    return mag, dire



# GOAL: create the sets of compass filters
# TECHNIQUE: rotated[mask] to create a set of filters that are rotations of their predecessors.
# angle_list is parallel to each list in filt_list_dict
# proto_dict and filt_list_dict have the same keys (filter names)
# each prototype in proto_dict consists of a center value C and 8 values (indexed 0 to 7) that will wrap around it, ie
#                                   3 2 1
#                                   4 C 0
#                                   5 6 7
__angle_list = [0.0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, -3*np.pi/4, -np.pi/2, -np.pi/4] # range is (-pi, pi]
__proto_dict = {"sobel":      (0, np.array([2, 1, 0, -1, -2, -1, 0, 1])),
                "kirsch":     (0, np.array([5, 5, -3, -3, -3, -3, -3, 5])),
                "robinson":   (0, np.array([1, 1, 0, -1, -1, -1, 0, 1])),
                "prewitt":    (2, np.array([1, 1, 1, -1, -1, -1, 1, 1]))      } #center is 2 not 0
__mask = np.array([[3, 2, 1],
                    [4, 0, 0],
                    [5, 6, 7]])
__filt_list_dict = {}
for name, (center, wrap) in __proto_dict.items():
    __filt_list_dict[name] = [None] * 8
    for i in range(8):
        rotated_wrap = np.roll(wrap, i)                  # rotates the coefficients
        __filt_list_dict[name][i] = rotated_wrap[__mask]     # assembles the coefficients into a matrix
        __filt_list_dict[name][i][1, 1] = center
#TESTING
# for name, filt_list in __filt_list_dict.items():
#     print(name)
#     for angle, f in zip(__angle_list, filt_list):
#         print(angle)
#         print(f)
# del angle
del name, center, wrap

def compass(src: np.ndarray, filt_type = "sobel", border_type: str = "replicate") -> Tuple[np.ndarray, np.ndarray]:
    '''
    Applies the compass edge detectors to the `src`
    '''
    try:
        __filt_list_dict[filt_type]
    except KeyError:
        raise ValueError("Unsupported filter type: " + filt_type)

    # responses of all 8 filters, stored in res_block as [filter, row, column]
    res_tup = tuple(filt._linear_filt(src, 
                                      f, #np.rot90(f, 2), 
                                      border_type) 
                    for f in __filt_list_dict[filt_type])
    res_block = np.stack(res_tup, 0)

    # magnitude is the maximum response from all 8 filters
    mag = np.max(res_block, 0)

    # angle is the angle of the filter with the maximum response
    angle_arr = np.array(__angle_list)
    dire = angle_arr[np.argmax(res_block, 0)]

    return mag, dire 



def mag_dir_display(mag: np.ndarray, dire: np.ndarray, threshold:float = 0.25) -> None:
    '''
    Displays an edge map, colored by orientation.\n
    Thresholding is done at `threshold` * max gradient magnitude to get an edge map, before the orientation color map is applied.
    '''
    angle_codes = np.round(dire * 4 / np.pi).astype(np.uint8)
    angle_codes[angle_codes == -4] = 4
    angle_codes = angle_codes + 4

    #thresholding at half max or lower??
    M = np.max(mag)
    Image.fromarray(np.round(mag / M * 255).astype(np.uint8)).show()
    angle_codes[mag < threshold * M] = 0

    im = Image.fromarray(angle_codes)
    palette_list = [0,0,0, 255,0,0, 255,125,0, 255,255,0, 0,255,0, 0,255,255, 0,0,255, 125,0,255, 255,0,255]
    im.putpalette(palette_list)
    im.show()
    im.close()




def zero_crossing(src: np.ndarray, sigma: float = 2.0, border_type: str = "replicate",
                  *, dthresh: float = 0.15) -> np.ndarray:
    '''
    Applies the Zero Crossing Edge Detector (based on second derivatives):
        Applies a LoG filter, and then selects the pixels with positive values that have a negative neighbor (implies a zero crossing between them) that have a strong change in laplacian value (strong feature) (determined by the `dthresh` parameter). Note, this additional condition breaks the closed contours we expect of a plain zero crossing filter, but removes much of the weaker features (mostly noise).\n
    The `dthresh` parameter is used as follows. A zero crossing is kept only if the laplacian values of both sides differ by more than `dthresh` * maximum value of the abs of the laplacian of this image.
    '''
    # laplacian of gaussian
    res = filt._LoG_filt(src, sigma, border_type)

    # scale for the next step
    M = np.max(abs(res))

    # identifies the positive pixels with negative neighbors and the zero pixels with both positive and negative neighbors
    # res = np.logical_or(np.logical_and(res > 0, filt.min_filt(res, 3, border_type) < 0), 
    #                     np.logical_and.reduce([res == 0, 
    #                                            filt.max_filt(res, 3, border_type) > 0, 
    #                                            filt.min_filt(res, 3, border_type) < 0]))
    min_neighbor = filt.min_filt(res, 3, border_type)
    res = np.logical_and.reduce([res > 0,  min_neighbor < 0, res - min_neighbor >= dthresh * M])
    return res.astype(np.uint8) * 180   




def canny(src: np.ndarray, border_type: str = "replicate", 
          *, sigma: float = 2.0, t_high: int = None, t_low: int = None) -> np.ndarray:
    '''
    Applies the canny filter to the `src` image to get an edge map of intensity 180 (grayscale, out of 255).\n
    `sigma` is the std dev of the gaussian filter used in step 1 of the canny filter. \n
    `t_high` is the high threshold. If `None` (default), it will be calculated by Otsu's method.\n
    `t_low` is the low threshold. If `None` (default), it will be set to half of `t_high`.
    '''
    # 1. gaussian blur
    im_blurred = filt._gaussian_filt(src, sigma, border_type)
    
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
    if t_high is None:
        def intraclass_variance(img, thresh):
            return np.nansum([np.mean(cls_mask) * np.var(img, where=cls_mask) 
                            for cls_mask in [img < thresh, img >= thresh]])
        t_high = min(intraclass_variance(mag, thresh) 
                    for thresh in range(np.min(mag).astype(int)+1, 
                                        np.max(mag).astype(int)+1)) # histogram is left-skewed, so t_high is pretty low
    if t_low == None:
        t_low = t_high * 0.5
    edge_map = (thinned_edges >= t_high).astype(np.uint8) + (thinned_edges >= t_low).astype(np.uint8) #edge_map has strong, weak and non edges take on the values 2, 1, 0 respectively
    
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




def unsharp(src: np.ndarray, amount: float = 1, thresh: float = 0.1, filt_type: str = "median", border_type: str = "replicate") -> np.ndarray:
    '''
    `amount` is the factor to multiply the mask by before adding it to the original image.
    typical values of `amount` range from 0.2 to 4.0.\n
    `thresh` is the relative threshold. The local contrast (gradient magnitude) at a pixel must be stronger than `thresh` * maximum local contrast for sharpening to take place (for the sharp mask to be added to that pixel of the original image).\n
    `filt_type` is to be one of the following: "laplacian" (which sharpens), "LoG" (sharpens as well), "median" (which unsharps), "gaussian" (unsharps as well)
    '''
    unsharp_dict = {"median": lambda src, border_type: filt.median_filt(src, 5, border_type), 
                    "gaussian": lambda src, border_type: filt._gaussian_filt(src, 2.0, border_type)}
    sharp_dict   = {"laplacian": lambda src, border_type: -filt._laplacian_filt(src, border_type), 
                    "LoG": lambda src, border_type: -filt._LoG_filt(src, 2.0, border_type)}
    try: 
        # M = I - H_smooth * I
        mask = src - unsharp_dict[filt_type](src, border_type) # mask contains the "sharp" elements
    except KeyError:
        try:
            # M = I - H_smooth * I
            mask = sharp_dict[filt_type](src, border_type) # mask contains the "sharp" elements
        except KeyError:
            raise ValueError("Unsupported filter type: " + filt_type)
    # I' <- I + a M (adaptive)
    mag, _ = sobel(src)
    M = np.max(mag)
    mask[mag < thresh * M] = 0
    dest = src + amount * mask
    return dest * 255 / np.max(dest)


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
        Image.fromarray(arr).show()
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
    print(disc_arr)
    # disc_arr = filt.gaussian_filt(disc_arr, 2)

    mag, dire = compass(disc_arr)
    print("mag")
    print(mag)
    print("dire")
    print(np.round(dire * 4 / np.pi, 2)) #angle codes [-4, 4]

def __test_edge_mag_with_tiny_disc(detector, round_size=2):
    IMG_SIZE = 10
    CENTER = IMG_SIZE // 2
    DISC_R = 1
    x = np.tile(np.arange(IMG_SIZE).reshape((-1, 1)), (1, IMG_SIZE))
    y = x.T
    disc_arr = (x - CENTER)**2 + (y - CENTER)**2 <= DISC_R**2
    disc_arr = disc_arr.astype(np.uint8) * 180
    print(disc_arr)
    print(np.round(detector(disc_arr), round_size))
    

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

def __test_unsharp(*im_list):
    blur_list = (filt._gaussian_filt(im, 1.0) for im in im_list)
    for blurred in blur_list:
        m = np.min(blurred)
        M = np.max(blurred)
        blurred_scaled = (blurred - m) / (M - m) * 255
        Image.fromarray(blurred_scaled).show()

        mag = unsharp(blurred, amount = 4)
        m = np.min(mag)
        M = np.max(mag)
        mag_scaled = None
        if M == m:
            mag_scaled = abs(mag)
        else:
            mag_scaled = (mag - m) / (M - m) * 255 # normalized
        Image.fromarray(mag_scaled).show()
        input("next? ")

def __test_mag_dir_display(use_compass, *im_list):
    detector = None
    if not use_compass:
        detector = sobel
    else:
        detector = compass #default is compass sobel
    for im in im_list:
        m = np.min(im)
        M = np.max(im)
        im_scaled = (im - m) / (M - m) * 255
        Image.fromarray(im_scaled).show()

        mag, dire = detector(im)
        mag_dir_display(mag, dire)
        #input("next? ")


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

    with resources.open_binary("my_img_lib", "resources", "cln1.gif") as clown_file:
        clown_im = Image.open(clown_file).convert("L") #it was a palette image!!!
        clown_arr = np.asarray(clown_im)
        clown_im.close()

    with resources.open_binary("my_img_lib", "resources", "ufo2noi2.gif") as ufo2_file: # No idea what image this is supposed to be
        ufo2_im = Image.open(ufo2_file).convert("L")
        ufo2_arr = np.asarray(ufo2_im)
        ufo2_im.close()

    with resources.open_binary("my_img_lib", "resources", "ren1.gif") as ren1_file: # No idea what image this is supposed to be
        ren1_im = Image.open(ren1_file).convert("L")
        ren1_arr = np.asarray(ren1_im)
        ren1_im.close()

    with resources.open_binary("my_img_lib", "resources", "prt2.gif") as prt2_file: # No idea what image this is supposed to be
        prt2_im = Image.open(prt2_file).convert("L")
        prt2_arr = np.asarray(prt2_im)
        prt2_im.close()
    
    # testing dx and dy
    #__test_sobel_xy(disc_arr)

    # testing sobel mag
    #__test_edge_detector(sobel, disc_arr, boats_arr, gt_arr)

    # testing compass mag and dir on tiny disc
    #__test_compass_with_tiny_disc()

    # testing compass mag
    #__test_edge_detector(lambda src: compass(src, "kirsch"), disc_arr, boats_arr, gt_arr)

    # testing mag_dir_display
    #__test_mag_dir_display(False, disc_arr, boats_arr, gt_arr, lizard_arr)#, clown_arr, ufo2_arr, ren1_arr, prt2_arr)
    __test_mag_dir_display(True, disc_arr, boats_arr, gt_arr, lizard_arr)

    # testing zero crossing
    #__test_edge_mag_with_tiny_disc(zero_crossing)
    #__test_edge_detector(zero_crossing, disc_arr)
    #__test_edge_detector(zero_crossing, gt_arr, lizard_arr, ufo2_arr, ren1_arr)
    #__test_edge_detector(zero_crossing, boats_arr, clown_arr, prt2_arr) # not so ideal
    # adjusting parameters for boats_arr
    #Image.fromarray(zero_crossing(boats_arr, sigma=1, dthresh=0.18)).show() #good detail but noisy
    #Image.fromarray(zero_crossing(boats_arr, sigma=2, dthresh=0.08)).show() #slightly less noisy, but more broken edges

    # testing canny filter
    #__test_edge_detector(canny, disc_arr, boats_arr, gt_arr, lizard_arr)
    #__test_edge_detector(canny, clown_arr, ufo2_arr, ren1_arr, prt2_arr)
    #Image.fromarray(canny(clown_arr, sigma=2, t_high=5)).show()
    #__analysis_of_canny_problems()

    # testing the unsharp filter
    #__test_unsharp(disc_arr, boats_arr, gt_arr, lizard_arr, clown_arr, ufo2_arr, ren1_arr, prt2_arr)    

    print("main completed.")

if __name__ == "__main__":
    __main()