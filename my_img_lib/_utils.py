import numpy as np
from numpy.typing import NDArray

def _add_border(im_arr: NDArray, K: int, L: int, border_type: str = "replicate") -> NDArray:
    '''Extends the im_arr by a horizontal border of width K above the image and below the image, 
    and by a vertical border of width L left of the image and right of the image\n
    Border_type is one of "black", "white", "replicate", "reflect", "wrap"'''
    H, W = im_arr.shape
    if border_type == "white":
        arr_new = np.full((2*K+H, 2*L+W), 1 if im_arr.dtype == np.bool_ else 255, dtype=im_arr.dtype)
        arr_new[K:H+K, L:W+L] = im_arr
        return arr_new
    arr_new = np.zeros((2*K+H, 2*L+W), dtype=im_arr.dtype)
    arr_new[K:H+K, L:W+L] = im_arr
    if border_type == "black":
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
    else:
        raise ValueError("Invalid border type: ", border_type)
    return arr_new

def _otsu(arr: NDArray) -> float:
    '''Given a numpy array `arr`, flattens it and determines the best threshold to partition it into two groups.\n
    Uses Otsu's method, which minimizes the intraclass variance.'''
    def intraclass_variance(thresh):
        # given a threshold, finds the intraclass variance.
        return np.nansum([np.mean(grp) * np.var(arr[grp]) for grp in (arr < thresh, arr >= thresh)])
    # threshold ranges from min +1 to max (inclusive)
    return min(range(np.min(arr) + 1, np.max(arr)), key=intraclass_variance)

def __main():
    #im = np.ones((3, 3), dtype=np.bool_)
    #print(_add_border(im, 1, 2, "black"))
    im = np.arange(12).reshape((3, 4))
    print(_add_border(im, 1, 2, "white"))

if __name__ == "__main__":
    __main()