Default model: FM U-Net (trained on separate FM frames). Use the model selector to compare the original Wijata CNN on the same image. Tip marker is a geometric estimate.
Open Needle_Spotter_Offline.html. Choose a PNG from 01_Test_Images. Compare with the matching filename in 02_Answers.
Yellow = model prediction of the needle. Magenta cross = estimated tip.
FM: green overlay = published needle mask. Binary mask PNG: white = needle. These frames do not provide an independently labeled tip.
Source: Hasan, Cai & Pramanik, FM-US-Video, published ex vivo test set (CC BY 4.0), https://doi.org/10.5281/zenodo.21896696 . Frame IDs are zero-based.
s683: green cross = start endpoint from the supplied s683.txt annotation for that frame of  The CSV uses original-frame pixel coordinates, top-left (0,0). Subtract 1 from the HTML display coordinates before comparing.
Frames are spaced across each source for demonstrations. Use only 01_Test_Images as input.

