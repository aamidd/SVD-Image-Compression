from PIL import Image
import numpy as np
import sys

def svd_compress(PATH):
    try:
        img = Image.open(PATH)
    except FileNotFoundError:
        return 1

    # matrix representation of the image
    A = np.array(img)

    # reconstructed RGB image
    rgb_recon = []

    for i in range(3):
        # current channel (R, G, or B)
        curr_channel = A[:, :, i]
        # SVD (Singular Value Decomposition)
        u, s, vh = np.linalg.svd(curr_channel)

        k = (int) (len(s) / 10)
        # current channel compressed
        channel_com = u[:, :k] @ np.diag(s[:k]) @ vh[:k, :]
        rgb_recon.append(channel_com)

    # A compressed
    A_com = np.stack(rgb_recon, axis=2)
    A_com = np.clip(A_com, 0, 255).astype(np.uint8)

    # image to save
    img_s = Image.fromarray(A_com)
    img_s.save(f"compressed_{PATH}")
    return 0

def compress(PATH):
    status = svd_compress(PATH)
    if status == 0:
        print(f'Successfully compressed "{PATH}"')
    else:
        print(f'Failed at compressing "{PATH}"')

if __name__ == "__main__":
    if len(sys.argv) == 1:
        PATH = input("> enter the path to the image: ")
        compress(PATH)
    else:
        for PATH in sys.argv[1:]:
            compress(PATH)
