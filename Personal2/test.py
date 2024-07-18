import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
from neural_net2 import train, use, t_imagearray, display_images
import random


def custom_im():
    img = Image.open("7_drawn copy.png")
    new_i = img.resize((28, 28)).convert('L')
    img_l = []
    for x in range(28):
        for y in range(28):
            img_l.append(255 - new_i.getpixel((y, x)))
    data = np.array(img_l).reshape(784, 1)
    return data


# train()
use(t_imagearray[15].reshape(784, 1))
print()
use(custom_im())
